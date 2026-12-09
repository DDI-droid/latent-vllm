from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0    # 0 means greedy
    max_tokens: int = 64
    ignore_eos: bool = False
    top_k: int = -1             # keep the k most likely tokens; -1 or 0 means off
    top_p: float = 1.0          # keep the smallest set of tokens whose probability adds up to top_p; 1.0 means off
    latent_steps: int = 0       # latent steps right after the prompt: the input is the realigned last hidden state, not a token
    latent_suffix: list[int] | None = None    # tokens forced after the latent steps (e.g. "</think>\n\n"), then free text
    latent_until: list[int] | None = None     # decode a token at every latent step; one of these ends latent mode early

    def __post_init__(self):
        assert self.temperature == 0 or self.temperature > 1e-10
        assert self.top_k == -1 or self.top_k >= 0
        assert 0.0 < self.top_p <= 1.0
        assert self.latent_steps >= 0
