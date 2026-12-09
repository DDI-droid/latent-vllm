import torch
import triton
import triton.language as tl

# Latent steps (LatentMAS): a decode row's input is a token embedding or a stored latent input, and a row in
# latent mode stores its realigned post-norm hidden state as its next latent input. One fused kernel each, so
# both run inside the decode CUDA graph, with no host work per row.


@triton.jit
def latent_embed_kernel(input_ids_ptr, latent_in_ptr, embed_ptr, latent_buf_ptr, out_ptr,
                        D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    src = tl.load(latent_in_ptr + row)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    if src >= 0:
        x = tl.load(latent_buf_ptr + src.to(tl.int64) * D + offs, mask=mask)
    else:
        token = tl.load(input_ids_ptr + row)
        x = tl.load(embed_ptr + token.to(tl.int64) * D + offs, mask=mask)
    tl.store(out_ptr + row.to(tl.int64) * D + offs, x, mask=mask)


def latent_embed(input_ids: torch.Tensor, latent_in: torch.Tensor, embed_weight: torch.Tensor,
                 latent_buf: torch.Tensor) -> torch.Tensor:
    """Row i's input embedding: latent_buf[latent_in[i]] if latent_in[i] >= 0, else embed_weight[input_ids[i]]."""
    n, d = input_ids.size(0), embed_weight.size(1)
    out = torch.empty(n, d, dtype=embed_weight.dtype, device=embed_weight.device)
    latent_embed_kernel[(n,)](input_ids, latent_in, embed_weight, latent_buf, out, D=d, BLOCK=triton.next_power_of_2(d))
    return out


@triton.jit
def latent_store_kernel(x_ptr, stride_x, latent_out_ptr, latent_buf_ptr, target_norm,
                        D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    dst = tl.load(latent_out_ptr + row)
    if dst < 0:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + row.to(tl.int64) * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * (target_norm / tl.maximum(tl.sqrt(tl.sum(x * x, axis=0)), 1e-6))
    tl.store(latent_buf_ptr + dst.to(tl.int64) * D + offs, y.to(latent_buf_ptr.dtype.element_ty), mask=mask)


def latent_store(x: torch.Tensor, latent_out: torch.Tensor, latent_buf: torch.Tensor, target_norm: float):
    """latent_buf[latent_out[i]] = x[i] * target_norm / ||x[i]|| (fp32 math), for the rows with latent_out[i] >= 0."""
    n, d = x.shape
    latent_store_kernel[(n,)](x, x.stride(0), latent_out, latent_buf, target_norm, D=d, BLOCK=triton.next_power_of_2(d))
