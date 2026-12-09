from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0    # 0 means greedy
    max_tokens: int = 64
    ignore_eos: bool = False
    top_k: int = -1             # keep the k most likely tokens; -1 or 0 means off
    top_p: float = 1.0          # keep the smallest set of tokens whose probability adds up to top_p; 1.0 means off

    def __post_init__(self):
        assert self.temperature == 0 or self.temperature > 1e-10
        assert self.top_k == -1 or self.top_k >= 0
        assert 0.0 < self.top_p <= 1.0
