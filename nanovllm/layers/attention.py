import torch
from torch import nn
import triton
import triton.language as tl

from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from nanovllm.utils.context import get_context

# FlexAttention must be compiled: the eager version materializes the full score matrix.
flex_attention = torch.compile(flex_attention)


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


def prefill_attention(q, k, v, k_cache, v_cache, scale):
    """Causal attention over packed variable-length sequences (replaces flash_attn_varlen_func)."""
    context = get_context()
    cu_q, cu_k = context.cu_seqlens_q, context.cu_seqlens_k
    device = q.device
    tokens = torch.arange(q.size(0), dtype=torch.int32, device=device)
    q_seq = torch.searchsorted(cu_q[1:], tokens, right=True)    # sequence index of each query token
    num_cached = cu_k.diff() - cu_q.diff()                      # tokens already in the cache, per sequence
    q_pos = tokens - cu_q[q_seq] + num_cached[q_seq]            # position of each query token in its sequence
    if context.block_tables is None:    # keys are exactly the new tokens
        k_seq, k_pos = q_seq, q_pos
    else:    # prefix cache: read each sequence's keys from the paged cache, padded to max_seqlen_k
        num_seqs, max_len, block_size = cu_q.numel() - 1, context.max_seqlen_k, k_cache.size(1)
        k_seq = torch.arange(num_seqs, device=device).repeat_interleave(max_len)
        k_pos = torch.arange(max_len, device=device).repeat(num_seqs)
        slots = context.block_tables[k_seq, k_pos // block_size].clamp_min(0) * block_size + k_pos % block_size
        k, v = k_cache.flatten(0, 1)[slots], v_cache.flatten(0, 1)[slots]

    def causal_within_seq(b, h, q_idx, kv_idx):
        return (q_seq[q_idx] == k_seq[kv_idx]) & (k_pos[kv_idx] <= q_pos[q_idx])

    block_mask = create_block_mask(causal_within_seq, None, None, q.size(0), k.size(0), device=device)
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))    # [1, heads, tokens, head_dim]
    # Main Triton kernel: AUTO picks flex-decoding below 128 queries, which has no valid config once queries x GQA group > 128.
    o = flex_attention(q, k, v, block_mask=block_mask, scale=scale, enable_gqa=True, kernel_options={"BACKEND": "TRITON"})
    return o.squeeze(0).transpose(0, 1)


def decode_attention(q, k_cache, v_cache, scale):
    """One query token per sequence against the paged KV cache (replaces flash_attn_with_kvcache)."""
    context = get_context()
    context_lens, block_tables = context.context_lens, context.block_tables
    num_blocks, block_size = k_cache.shape[:2]
    num_used = (context_lens + block_size - 1) // block_size    # cache blocks used per sequence
    last_block = block_tables.gather(1, (num_used - 1).clamp_min(0).long().unsqueeze(1)).squeeze(1)
    last_len = context_lens - (num_used - 1) * block_size        # filled slots in the last block

    def in_context(b, h, q_idx, kv_idx):
        return (kv_idx // block_size != last_block[b]) | (kv_idx % block_size < last_len[b])

    # Each sequence visits only its own cache blocks; the kv index is the slot in the whole cache.
    block_mask = BlockMask.from_kv_blocks(
        num_used.view(-1, 1, 1), block_tables.clamp_min(0)[:, None, None, :],
        BLOCK_SIZE=(128, block_size), mask_mod=in_context,
        seq_lengths=(1, num_blocks * block_size), compute_q_blocks=False,
    )
    k, v = (x.flatten(0, 1).transpose(0, 1).unsqueeze(0) for x in (k_cache, v_cache))    # [1, kv_heads, slots, head_dim]
    o = flex_attention(q.unsqueeze(2), k, v, block_mask=block_mask, scale=scale, enable_gqa=True)
    return o.squeeze(2)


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
