import torch
from torch import nn


def apply_top_k_top_p(logits: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """Set logits outside each row's top-k / top-p set to -inf.

    logits: [B, V], already divided by the temperature. top_ks: int64 [B], <= 0 means off.
    top_ps: float32 [B], 1.0 means off. Order as in HF transformers: top-k first, then top-p
    on the renormalised top-k distribution. The most likely token is always kept.
    """
    vocab = logits.size(-1)
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    ranks = torch.arange(vocab, device=logits.device).unsqueeze(0)
    k = torch.where(top_ks > 0, top_ks, vocab).unsqueeze(1)
    drop = ranks >= k
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
    probs = sorted_logits.softmax(dim=-1)
    mass_before = probs.cumsum(dim=-1) - probs      # probability of the strictly more likely tokens
    p = top_ps.unsqueeze(1)
    drop = drop | ((mass_before >= p) & (p < 1.0))
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
    return torch.empty_like(logits).scatter_(1, sorted_idx, sorted_logits)


class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor,
                top_ks: torch.Tensor | None = None, top_ps: torch.Tensor | None = None):
        logits = logits.float()
        greedy = temperatures == 0
        greedy_tokens = logits.argmax(dim=-1)
        logits = logits.div_(torch.where(greedy, 1.0, temperatures).unsqueeze(dim=1))
        if top_ks is not None:
            logits = apply_top_k_top_p(logits, top_ks, top_ps)
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return torch.where(greedy, greedy_tokens, sample_tokens)
