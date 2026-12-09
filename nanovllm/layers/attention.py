from functools import lru_cache

import torch
from torch import nn
import triton
import triton.language as tl

from nanovllm.utils.context import get_context

# Isolation: a sequence attends only to its own keys and values. Prefill reads the sequence's own new tokens,
# or its own block table; decode reads its own block table. In both, the kernels load only the cache slots of
# the sequence's positions below its length: no other slot (another sequence's block, a stale block-table
# entry past the sequence's blocks, unwritten slots in its last block) is ever read, so nothing in them,
# not even NaN, can reach the output. Cross-stream reads, when a feature wants them, must be explicit.

LOG2E = 1.4426950408889634


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


@triton.jit
def _kv_rows(block_tables_ptr, seq, n, offs_n, k_start, stride_bt, stride_block, stride_tok,
             PAGE: tl.constexpr, PAGED: tl.constexpr):
    """Row offsets of key positions n + offs_n of one sequence. A tile never crosses a cache block
    (n is a multiple of the tile size, which divides PAGE), so it costs one block-table read."""
    if PAGED:
        block = tl.load(block_tables_ptr + seq * stride_bt + n // PAGE).to(tl.int64)
        rows = block * stride_block + (n % PAGE + offs_n).to(tl.int64) * stride_tok
    else:
        rows = (k_start + n + offs_n).to(tl.int64) * stride_tok
    return rows


@triton.jit
def _prefill_tile(acc, m_i, l_i, q, q_pos, n, k_len, offs_n, offs_d, k_ptr, v_ptr, k_head, v_head,
                  block_tables_ptr, seq, k_start, stride_bt, stride_k_block, stride_k_tok,
                  stride_v_block, stride_v_tok, qk_scale,
                  PAGE: tl.constexpr, PAGED: tl.constexpr, CAUSAL_MASK: tl.constexpr):
    k_pos = n + offs_n
    valid = k_pos < k_len
    k_rows = _kv_rows(block_tables_ptr, seq, n, offs_n, k_start, stride_bt, stride_k_block, stride_k_tok, PAGE, PAGED)
    k = tl.load(k_ptr + k_head + k_rows[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
    s = tl.dot(q, tl.trans(k)) * qk_scale
    if CAUSAL_MASK:
        s = tl.where(valid[None, :] & (k_pos[None, :] <= q_pos[:, None]), s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    v_rows = _kv_rows(block_tables_ptr, seq, n, offs_n, k_start, stride_bt, stride_v_block, stride_v_tok, PAGE, PAGED)
    v = tl.load(v_ptr + v_head + v_rows[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m_new, l_i


@triton.jit
def prefill_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, cu_q_ptr, cu_k_ptr, block_tables_ptr, qk_scale,
    stride_q_tok, stride_q_head, stride_k_block, stride_k_tok, stride_k_head,
    stride_v_block, stride_v_tok, stride_v_head, stride_o_tok, stride_o_head, stride_bt,
    GROUP: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    PAGE: tl.constexpr, PAGED: tl.constexpr,
):
    """Causal attention of one sequence's new tokens (a BLOCK_M tile, one head) over that sequence's keys:
    its new tokens (PAGED=False) or its whole cache through its block table (PAGED=True, prefix cache)."""
    head = tl.program_id(0)
    m_block = tl.program_id(1)
    seq = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + seq)
    q_len = tl.load(cu_q_ptr + seq + 1) - q_start
    if m_block * BLOCK_M >= q_len:
        return
    k_start = tl.load(cu_k_ptr + seq)
    k_len = tl.load(cu_k_ptr + seq + 1) - k_start
    num_cached = k_len - q_len
    offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q_valid = offs_m < q_len
    q_pos = num_cached + offs_m
    q_rows = (q_start + offs_m).to(tl.int64) * stride_q_tok + head * stride_q_head
    q = tl.load(q_ptr + q_rows[:, None] + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    k_head = (head // GROUP) * stride_k_head
    v_head = (head // GROUP) * stride_v_head
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    lo = (num_cached + m_block * BLOCK_M) // BLOCK_N * BLOCK_N    # keys below lo: visible to every query of the tile
    hi = tl.minimum(k_len, num_cached + (m_block + 1) * BLOCK_M)    # keys at or past hi: visible to none
    for n in range(0, lo, BLOCK_N):
        acc, m_i, l_i = _prefill_tile(acc, m_i, l_i, q, q_pos, n, k_len, offs_n, offs_d, k_ptr, v_ptr, k_head, v_head,
                                      block_tables_ptr, seq, k_start, stride_bt, stride_k_block, stride_k_tok,
                                      stride_v_block, stride_v_tok, qk_scale, PAGE, PAGED, False)
    for n in range(lo, hi, BLOCK_N):
        acc, m_i, l_i = _prefill_tile(acc, m_i, l_i, q, q_pos, n, k_len, offs_n, offs_d, k_ptr, v_ptr, k_head, v_head,
                                      block_tables_ptr, seq, k_start, stride_bt, stride_k_block, stride_k_tok,
                                      stride_v_block, stride_v_tok, qk_scale, PAGE, PAGED, True)
    o = acc / l_i[:, None]
    o_rows = (q_start + offs_m).to(tl.int64) * stride_o_tok + head * stride_o_head
    tl.store(o_ptr + o_rows[:, None] + offs_d[None, :], o.to(o_ptr.dtype.element_ty), mask=q_valid[:, None])


@triton.jit
def decode_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, o_ptr, part_o_ptr, part_lse_ptr, block_tables_ptr, context_lens_ptr, qk_scale,
    stride_q_seq, stride_q_head, stride_k_block, stride_k_tok, stride_k_head,
    stride_v_block, stride_v_tok, stride_v_head, stride_o_seq, stride_o_head, stride_bt,
    GROUP: tl.constexpr, GROUP_PAD: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
    PAGE: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    """One query token per sequence, all GROUP query heads of one kv head, over split `split` of the
    sequence's context. Reads block_tables[seq, j] only for the blocks holding positions < context_lens[seq]."""
    seq = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    ctx = tl.load(context_lens_ptr + seq)
    split_len = tl.cdiv(tl.cdiv(ctx, BLOCK_N), NUM_SPLITS) * BLOCK_N
    start = split * split_len
    end = tl.minimum(start + split_len, ctx)
    offs_g = tl.arange(0, GROUP_PAD)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    heads = kv_head * GROUP + offs_g
    g_valid = offs_g < GROUP
    q = tl.load(q_ptr + seq * stride_q_seq + heads[:, None] * stride_q_head + offs_d[None, :], mask=g_valid[:, None], other=0.0)
    k_head = kv_head * stride_k_head
    v_head = kv_head * stride_v_head
    m_i = tl.full([GROUP_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([GROUP_PAD], tl.float32)
    acc = tl.zeros([GROUP_PAD, HEAD_DIM], tl.float32)
    for n in range(start, end, BLOCK_N):
        valid = n + offs_n < end
        block = tl.load(block_tables_ptr + seq * stride_bt + n // PAGE).to(tl.int64)
        slots = (n % PAGE + offs_n).to(tl.int64)
        k = tl.load(k_cache_ptr + block * stride_k_block + k_head + slots[:, None] * stride_k_tok + offs_d[None, :],
                    mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_cache_ptr + block * stride_v_block + v_head + slots[:, None] * stride_v_tok + offs_d[None, :],
                    mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]    # an empty split or context gives 0, not NaN
    if NUM_SPLITS == 1:
        tl.store(o_ptr + seq * stride_o_seq + heads[:, None] * stride_o_head + offs_d[None, :],
                 o.to(o_ptr.dtype.element_ty), mask=g_valid[:, None])
    else:
        part = (seq * tl.num_programs(1) * GROUP + heads) * NUM_SPLITS + split
        tl.store(part_o_ptr + part[:, None] * HEAD_DIM + offs_d[None, :], o, mask=g_valid[:, None])
        tl.store(part_lse_ptr + part, tl.where(l_i > 0, m_i + tl.log2(l_i), float("-inf")), mask=g_valid)


@triton.jit
def decode_reduce_kernel(part_o_ptr, part_lse_ptr, o_ptr, stride_o_seq, stride_o_head,
                         HEAD_DIM: tl.constexpr, NUM_SPLITS: tl.constexpr):
    """Merges the splits of one (sequence, head) by their log-sum-exp."""
    seq = tl.program_id(0)
    head = tl.program_id(1)
    part = (seq * tl.num_programs(1) + head) * NUM_SPLITS + tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)
    lse = tl.load(part_lse_ptr + part)
    w = tl.where(lse > float("-inf"), tl.exp2(lse - tl.max(lse, 0)), 0.0)
    o = tl.sum(w[:, None] * tl.load(part_o_ptr + part[:, None] * HEAD_DIM + offs_d[None, :]), 0)
    o = o / tl.maximum(tl.sum(w, 0), 1e-30)
    tl.store(o_ptr + seq * stride_o_seq + head * stride_o_head + offs_d, o.to(o_ptr.dtype.element_ty))


PREFILL_BLOCK_M, PREFILL_BLOCK_N, PREFILL_WARPS, PREFILL_STAGES = 128, 64, 8, 2
DECODE_BLOCK_N, DECODE_WARPS, DECODE_STAGES, DECODE_MAX_SPLITS = 64, 4, 2, 16


@lru_cache
def num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def decode_num_splits(num_seqs: int, num_kv_heads: int, device: torch.device) -> int:
    """Splits of each context so that about 4 programs per SM run. Depends only on the batch size, so a
    CUDA graph captured for a batch size keeps one kernel whatever the context lengths are."""
    want = triton.cdiv(4 * num_sms(device.index or 0), num_seqs * num_kv_heads)
    return min(DECODE_MAX_SPLITS, triton.next_power_of_2(want))


def prefill_attention(q, k, v, k_cache, v_cache, scale):
    """Causal attention over packed variable-length sequences (replaces flash_attn_varlen_func)."""
    context = get_context()
    num_tokens, num_heads, head_dim = q.shape
    num_seqs = context.cu_seqlens_q.numel() - 1
    o = torch.empty_like(q)
    paged = context.block_tables is not None    # prefix cache or a later chunk: read keys through the block table
    if paged:
        k, v, block_tables = k_cache, v_cache, context.block_tables
        page = k_cache.size(1)
        assert page % PREFILL_BLOCK_N == 0
        stride_k_block, stride_v_block, stride_bt = k_cache.stride(0), v_cache.stride(0), block_tables.stride(0)
        stride_k_tok, stride_k_head, stride_v_tok, stride_v_head = k_cache.stride(1), k_cache.stride(2), v_cache.stride(1), v_cache.stride(2)
    else:
        block_tables, page, stride_k_block, stride_v_block, stride_bt = context.cu_seqlens_k, PREFILL_BLOCK_N, 0, 0, 0
        stride_k_tok, stride_k_head, stride_v_tok, stride_v_head = k.stride(0), k.stride(1), v.stride(0), v.stride(1)
    grid = (num_heads, triton.cdiv(context.max_seqlen_q, PREFILL_BLOCK_M), num_seqs)
    prefill_kernel[grid](
        q, k, v, o, context.cu_seqlens_q, context.cu_seqlens_k, block_tables, scale * LOG2E,
        q.stride(0), q.stride(1), stride_k_block, stride_k_tok, stride_k_head,
        stride_v_block, stride_v_tok, stride_v_head, o.stride(0), o.stride(1), stride_bt,
        GROUP=num_heads // k.size(-2), HEAD_DIM=head_dim, BLOCK_M=PREFILL_BLOCK_M, BLOCK_N=PREFILL_BLOCK_N,
        PAGE=page, PAGED=paged, num_warps=PREFILL_WARPS, num_stages=PREFILL_STAGES,
    )
    return o


def decode_attention(q, k_cache, v_cache, scale):
    """One query token per sequence against the paged KV cache (replaces flash_attn_with_kvcache).
    Fixed shapes: the grid depends only on the batch size; block tables of any width (in CUDA graphs:
    the padded buffer) and context lengths are read on the GPU, so nothing recompiles."""
    context = get_context()
    context_lens, block_tables = context.context_lens, context.block_tables
    num_seqs, num_heads, head_dim = q.shape
    num_kv_heads, page = k_cache.size(2), k_cache.size(1)
    group = num_heads // num_kv_heads
    assert page % DECODE_BLOCK_N == 0
    splits = decode_num_splits(num_seqs, num_kv_heads, q.device)
    o = torch.empty_like(q)
    if splits > 1:
        part_o = torch.empty(num_seqs, num_heads, splits, head_dim, dtype=torch.float32, device=q.device)
        part_lse = torch.empty(num_seqs, num_heads, splits, dtype=torch.float32, device=q.device)
    else:
        part_o = part_lse = o
    decode_kernel[(num_seqs, num_kv_heads, splits)](
        q, k_cache, v_cache, o, part_o, part_lse, block_tables, context_lens, scale * LOG2E,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), o.stride(0), o.stride(1), block_tables.stride(0),
        GROUP=group, GROUP_PAD=max(16, triton.next_power_of_2(group)), HEAD_DIM=head_dim, BLOCK_N=DECODE_BLOCK_N,
        PAGE=page, NUM_SPLITS=splits, num_warps=DECODE_WARPS, num_stages=DECODE_STAGES,
    )
    if splits > 1:
        decode_reduce_kernel[(num_seqs, num_heads)](part_o, part_lse, o, o.stride(0), o.stride(1),
                                                    HEAD_DIM=head_dim, NUM_SPLITS=splits, num_warps=4)
    return o


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            o = prefill_attention(q, k, v, k_cache, v_cache, self.scale)
        else:    # decode
            o = decode_attention(q, k_cache, v_cache, self.scale)
        return o
