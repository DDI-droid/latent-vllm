"""CPU tests for top-k / top-p filtering (run: python tests/test_sampler.py). Needs torch; transformers is optional."""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nanovllm.layers.sampler import apply_top_k_top_p  # noqa: E402
from nanovllm.sampling_params import SamplingParams  # noqa: E402


def reference_keep(row: torch.Tensor, k: int, p: float) -> set[int]:
    """Brute force: top-k first, then the smallest most-likely prefix with probability >= p."""
    order = torch.argsort(row, descending=True, stable=True).tolist()
    if k > 0:
        order = order[:k]
    probs = torch.softmax(row[order].double(), dim=0).tolist()
    if p >= 1.0:
        return set(order)
    keep, mass = [], 0.0
    for tok, pr in zip(order, probs):
        keep.append(tok)
        mass += pr
        if mass >= p:
            break
    return set(keep)


class TestTopKTopP(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)

    def check(self, logits, ks, ps):
        out = apply_top_k_top_p(logits.clone(), torch.tensor(ks), torch.tensor(ps, dtype=torch.float32))
        for i in range(logits.size(0)):
            kept = set(torch.nonzero(torch.isfinite(out[i])).flatten().tolist())
            ref = reference_keep(logits[i], ks[i], ps[i])
            self.assertEqual(kept, ref, f"row {i} k={ks[i]} p={ps[i]}")
            finite = torch.isfinite(out[i])
            self.assertTrue(torch.equal(out[i][finite], logits[i][finite]))   # kept logits are unchanged

    def test_mixed_rows(self):
        V = 1000
        logits = torch.randn(8, V) * 3
        ks = [-1, 0, 20, 1, 50, -1, 20, 999]
        ps = [1.0, 0.95, 1.0, 0.5, 0.9, 0.3, 0.95, 0.999]
        self.check(logits, ks, ps)

    def test_peaked_and_flat(self):
        V = 500
        peaked = torch.full((V,), -10.0); peaked[7] = 10.0
        flat = torch.zeros(V)
        logits = torch.stack([peaked, flat, flat])
        self.check(logits, [20, 20, -1], [0.95, 0.95, 0.5])

    def test_off_keeps_everything(self):
        logits = torch.randn(4, 300)
        out = apply_top_k_top_p(logits.clone(), torch.tensor([-1, 0, -1, 0]), torch.ones(4))
        self.assertTrue(torch.equal(out, logits))

    def test_matches_hf_warpers(self):
        try:
            from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper
        except Exception:
            self.skipTest("transformers not available")
        logits = torch.randn(6, 2000) * 2
        for k, p in [(20, 0.95), (-1, 0.9), (50, 1.0), (5, 0.6)]:
            ours = apply_top_k_top_p(logits.clone(), torch.full((6,), k), torch.full((6,), p))
            ref = logits.clone()
            if k > 0:
                ref = TopKLogitsWarper(top_k=k)(None, ref)
            if p < 1.0:
                ref = TopPLogitsWarper(top_p=p)(None, ref)
            self.assertTrue(torch.equal(torch.isfinite(ours), torch.isfinite(ref)), f"k={k} p={p}")

    def test_sampling_stays_in_set(self):
        logits = torch.randn(1, 400).repeat(2000, 1)
        filt = apply_top_k_top_p(logits.clone(), torch.full((2000,), 20), torch.full((2000,), 0.9))
        probs = torch.softmax(filt, dim=-1)
        draws = probs.div(torch.empty_like(probs).exponential_(1).clamp_min(1e-10)).argmax(dim=-1)
        allowed = set(torch.nonzero(torch.isfinite(filt[0])).flatten().tolist())
        self.assertTrue(set(draws.tolist()) <= allowed)

    def test_params(self):
        SamplingParams(temperature=0.6, top_k=20, top_p=0.95)
        SamplingParams(temperature=0.6, max_tokens=256)      # old positional and keyword use still works
        with self.assertRaises(AssertionError):
            SamplingParams(top_p=0.0)
        with self.assertRaises(AssertionError):
            SamplingParams(top_k=-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
