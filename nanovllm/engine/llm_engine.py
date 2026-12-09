import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        self.add_group([prompt], sampling_params)

    def add_group(self, prompts: list[str] | list[list[int]], sampling_params: SamplingParams | list[SamplingParams]) -> list[int]:
        """sampling_params: shared by the streams, or one per stream."""
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        assert len(sps) == len(prompts)
        assert not (any(sp.latent_steps for sp in sps) and self.ps), "latent steps need tensor_parallel_size 1"
        seqs = [Sequence(self.tokenizer.encode(p) if isinstance(p, str) else p, sp) for p, sp in zip(prompts, sps)]
        self.scheduler.add_group(seqs)
        return [seq.seq_id for seq in seqs]

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        finished_groups = self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, self.output(seq)) for group in finished_groups for seq in group.seqs]
        return outputs, num_tokens

    def output(self, seq: Sequence) -> dict:
        """Text and token ids exclude latent positions; the shadow tokens are those decoded at latent positions."""
        return {"text": self.tokenizer.decode(seq.completion_token_ids), "token_ids": seq.completion_token_ids,
                "num_latent_steps": seq.num_latent_tokens, "latent_shadow_token_ids": seq.latent_shadow_token_ids}

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = self.run_until_finished(pbar)
        return [outputs[seq_id] for seq_id in sorted(outputs.keys())]

    def generate_groups(
        self,
        groups: list[list[str]] | list[list[list[int]]],
        sampling_params: SamplingParams | list[SamplingParams] | list[list[SamplingParams]],
        use_tqdm: bool = True,
    ) -> list[list[dict]]:
        """Each group is the N stream prompts of one problem; sampling_params is shared, one per group, or one
        list per group with one per stream. Returns one list of outputs per group, in stream order."""
        pbar = tqdm(total=sum(map(len, groups)), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(groups)
        seq_ids = [self.add_group(prompts, sp) for prompts, sp in zip(groups, sampling_params)]
        outputs = self.run_until_finished(pbar)
        return [[outputs[i] for i in ids] for ids in seq_ids]

    def run_until_finished(self, pbar) -> dict[int, dict]:
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, out in output:
                outputs[seq_id] = out
                pbar.update(1)
        pbar.close()
        return outputs
