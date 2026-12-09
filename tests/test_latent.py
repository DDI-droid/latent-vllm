"""CPU tests for latent steps (SamplingParams.latent_steps, latent_suffix, latent_until). No torch, no GPU: the
engine runs with a fake model runner that follows ModelRunner.run's latent contract. From the repo root:

    python -m unittest discover -s tests -v

The fake model's "hidden state" at a position is a hash of every input so far, where the input at a latent
position is the hidden state of the position before it (realign = identity here). Tokens are a fixed function of
the hidden state, so outputs cannot depend on batching or chunking, and a reference that runs one sequence
alone (expected_latent) gives the exact expected outputs.
"""
import os
import pickle
import random
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_group_scheduler as base  # noqa: E402  (stubs torch, transformers and tqdm when missing)

from nanovllm.engine.llm_engine import LLMEngine  # noqa: E402
from nanovllm.engine.scheduler import Scheduler  # noqa: E402
from nanovllm.engine.sequence import LATENT_TOKEN, Sequence  # noqa: E402
from nanovllm.sampling_params import SamplingParams  # noqa: E402

EOS, VOCAB = base.EOS, base.VOCAB
NUM_WORKLOADS = int(os.environ.get("LATENT_TEST_WORKLOADS", "1000")) // 2


def latent_input(h):    # a fed-back hidden state, as an input id no token can have
    return -2 - h % (1 << 40)


def hidden(inputs):
    return hash(tuple(inputs))


def model_token(h, p_eos):
    rng = random.Random(h)
    return EOS if rng.random() < p_eos else rng.randrange(1, VOCAB)


def expected_latent(prompt, sp, p_eos, script=None):
    """One sequence alone: (text token ids, number of latent steps, shadow token ids)."""
    inputs, text, shadow = list(prompt), [], []
    num_latent = num_forced = 0
    stopped = False
    while True:
        h = hidden(inputs)
        decided = script[len(inputs) - len(prompt)] if script else model_token(h, p_eos)
        if not stopped and num_latent < sp.latent_steps:
            if decided not in (sp.latent_until or []):
                if sp.latent_until:
                    shadow.append(decided)
                inputs.append(latent_input(h))
                num_latent += 1
                continue
            stopped = True
        elif not stopped and num_forced < len(sp.latent_suffix or []):
            inputs.append(sp.latent_suffix[num_forced])
            text.append(sp.latent_suffix[num_forced])
            num_forced += 1
            if len(text) == sp.max_tokens:
                return text, num_latent, shadow
            continue
        inputs.append(decided)
        text.append(decided)
        if (not sp.ignore_eos and decided == EOS) or len(text) == sp.max_tokens:
            return text, num_latent, shadow


class FakeLatentRunner:
    """ModelRunner.run's contract: a row whose last token is LATENT_TOKEN takes the stored realigned hidden state
    as input; a row in latent mode stores its hidden state for its next step (not after a non-final prefill chunk)
    and is sampled only if it has latent_until; a sampled latent_until token is not stored. With a script, the token decided at the position
    after k inputs past the prompt is script[k]."""

    def __init__(self, p_eos=0.0, script=None):
        self.p_eos, self.script = p_eos, script
        self.latent_inputs = {}
        self.fed = defaultdict(list)    # seq_id -> latent inputs consumed, in order
        self.decode_batches = []        # per decode step: (group id, stream, k, mode of the row's input)
        self.decode_inputs = defaultdict(list)    # seq_id -> input of each decode step
        self.stats = Counter()

    def call(self, method, seqs, is_prefill):
        assert method == "run"
        token_ids, batch = [], []
        for seq in seqs:
            end = seq.num_cached_tokens + seq.num_scheduled_tokens
            if is_prefill:
                assert LATENT_TOKEN not in seq.token_ids[:end], "a latent position is never prefilled"
            else:
                assert end == len(seq) and seq.num_scheduled_tokens == 1
                if seq.last_token == LATENT_TOKEN:
                    self.fed[seq.seq_id].append(self.latent_inputs.pop(seq.seq_id))
                    mode = "latent"
                elif seq.num_forced_tokens and seq.num_completion_tokens == seq.num_forced_tokens:
                    mode = "forced"
                else:
                    mode = "token"
                batch.append((seq.group_id, seq.stream_idx, seq.decode_step, mode))
                self.decode_inputs[seq.seq_id].append(seq.last_token)
                self.stats[f"{mode} rows"] += 1
            fed = iter(self.fed[seq.seq_id])
            inputs = [latent_input(next(fed)) if t == LATENT_TOKEN else t for t in seq.token_ids[:end]]
            assert next(fed, None) is None, "each latent position takes exactly one fed-back hidden state"
            h = hidden(inputs)
            if not seq.in_latent_mode or seq.latent_until:
                token_id = self.script[end - seq.num_prompt_tokens] if self.script else model_token(h, self.p_eos)
            else:
                token_id = LATENT_TOKEN
            if seq.in_latent_mode and token_id not in seq.latent_until and end == len(seq):
                self.latent_inputs[seq.seq_id] = h
            token_ids.append(token_id)
        if not is_prefill:
            self.decode_batches.append(batch)
            self.stats["decode steps with mixed modes"] += len({m for *_, m in batch}) > 1
        return token_ids


def make_engine(config, runner):
    Sequence.block_size = config.kvcache_block_size
    engine = LLMEngine.__new__(LLMEngine)    # skips __init__: no model, no GPU, no tokenizer files
    engine.scheduler = Scheduler(config)
    engine.model_runner = runner
    engine.tokenizer = base.FakeTokenizer()
    engine.ps = []
    return engine


def check_state(test, engine, live_seqs):
    """KV accounting and prefix-cache invariants, after every step."""
    bm, bs = engine.scheduler.block_manager, engine.scheduler.block_size
    for h, block_id in bm.hash_to_block_id.items():
        if bm.blocks[block_id].hash == h:
            test.assertNotIn(LATENT_TOKEN, bm.blocks[block_id].token_ids, "a block with a latent position is hashed")
    for seq in live_seqs:
        p, n = seq.num_prompt_tokens, seq.num_latent_tokens
        test.assertEqual(seq.token_ids[p:p + n], [LATENT_TOKEN] * n, "latent positions follow the prompt")
        test.assertNotIn(LATENT_TOKEN, seq.token_ids[:p] + seq.token_ids[p + n:])
        test.assertEqual(len(seq), p + n + seq.num_completion_tokens)
        test.assertEqual(seq.completion_token_ids, seq.token_ids[p + n:])
        if seq.block_table and not seq.is_prefill:
            test.assertEqual(len(seq.block_table), base.ceil_div(seq.num_cached_tokens, bs))
            test.assertGreaterEqual(seq.num_cached_tokens, len(seq) - 1)
        if seq.latent_steps and seq.block_table:
            for i in range(p // bs, len(seq.block_table)):    # from the block of the first latent position on
                block = bm.blocks[seq.block_table[i]]
                test.assertEqual(block.hash, -1, "a block at or after a latent position is hashed")
                test.assertEqual(block.ref_count, 1, "a block at or after a latent position is shared")


def run_engine(test, engine, groups):
    """groups: list of (prompts, sampling params). Steps the engine to the end, checking invariants every step."""
    ids = [engine.add_group(prompts, sp) for prompts, sp in groups]
    seqs = list(engine.scheduler.waiting)
    outputs, steps = {}, 0
    while not engine.is_finished():
        out, _ = engine.step()
        outputs.update(out)
        check_state(test, engine, [q for q in seqs if not q.is_finished])
        steps += 1
        assert steps < 100_000
    test.assertEqual(len(engine.scheduler.block_manager.free_block_ids), len(engine.scheduler.block_manager.blocks))
    test.assertFalse(engine.model_runner.latent_inputs, "every stored latent input is consumed")
    return [[outputs[i] for i in g] for g in ids], seqs


def check_lockstep(test, runner):
    for batch in runner.decode_batches:
        order = [gid for i, (gid, *_) in enumerate(batch) if i == 0 or batch[i - 1][0] != gid]
        test.assertEqual(len(order), len(set(order)), "a group's rows are contiguous")
        by_group = defaultdict(list)
        for gid, stream, k, _ in batch:
            by_group[gid].append((stream, k))
        for rows in by_group.values():
            test.assertEqual([s for s, _ in rows], sorted(s for s, _ in rows))
            test.assertEqual(len({k for _, k in rows}), 1, "members of a group decode position k in the same step")


def random_latent_sp(rng):
    suffix = [rng.randrange(1, VOCAB) for _ in range(rng.randint(1, 3))] if rng.random() < 0.5 else None
    if suffix and rng.random() < 0.2:
        suffix[0] = EOS    # a forced EOS does not end the sequence
    until = rng.sample(range(1, VOCAB), rng.randint(1, 2)) if rng.random() < 0.5 else None
    return SamplingParams(max_tokens=rng.randint(1, 16), ignore_eos=rng.random() < 0.3,
                          latent_steps=rng.choice([0, rng.randint(1, 12)]), latent_suffix=suffix, latent_until=until)


class LatentRandomWorkloadTests(unittest.TestCase):

    def test_random_workloads_match_one_sequence_reference(self):
        totals = Counter()
        for w in range(NUM_WORKLOADS):
            rng = random.Random(9000 + w)
            bs = rng.choice([2, 4, 8])
            system = [rng.randrange(1, VOCAB) for _ in range(rng.randrange(3 * bs))]
            groups = []    # (stream prompts, shared sampling params), as LLM.generate_groups takes them
            for _ in range(rng.randint(1, 6)):
                prompts = [(system if rng.random() < 0.5 else []) + [rng.randrange(1, VOCAB) for _ in range(rng.randint(1, 10))]
                           for _ in range(rng.randint(1, 4))]
                groups.append((prompts, random_latent_sp(rng)))
            # KV for every sequence at its longest at once, so no preemption (it raises for latent sequences)
            footprint = sum(base.ceil_div(len(p) + sp.latent_steps + sp.max_tokens, bs) for ps, sp in groups for p in ps)
            largest = max(len(ps) for ps, _ in groups)
            p_eos = rng.choice([0.0, 0.1, 0.3])
            config = base.make_config(bs, footprint, rng.randint(largest, largest + 4), rng.choice([rng.randint(1, 8), 64]))
            runner = FakeLatentRunner(p_eos)
            engine = make_engine(config, runner)
            outputs, _ = run_engine(self, engine, groups)
            for (prompts, sp), outs in zip(groups, outputs):
                for prompt, out in zip(prompts, outs):
                    text, num_latent, shadow = expected_latent(prompt, sp, p_eos)
                    self.assertEqual(out["token_ids"], text, f"workload {w}")
                    self.assertEqual(out["text"], base.FakeTokenizer().decode(text))
                    self.assertEqual((out["num_latent_steps"], out["latent_shadow_token_ids"]), (num_latent, shadow))
                    totals["latent steps"] += num_latent
                    totals["stopped by latent_until"] += num_latent < sp.latent_steps
                    totals["EOS in shadow tokens"] += EOS in shadow
            check_lockstep(self, runner)
            totals += runner.stats
        print(f"\n[latent random workloads] {NUM_WORKLOADS} workloads: {dict(totals)}")
        for key in ["latent rows", "forced rows", "token rows", "decode steps with mixed modes", "stopped by latent_until",
                    "EOS in shadow tokens"]:
            self.assertGreater(totals[key], 0, f"random workloads never exercised: {key}")

    def test_groups_with_different_latent_steps_per_stream(self):
        """Streams of one group with different latent settings: built by hand, since add_group takes one
        SamplingParams. All members must still decode position k in the same step."""
        for w in range(NUM_WORKLOADS // 5):
            rng = random.Random(20000 + w)
            config = base.make_config(4, 4096, 16, rng.choice([3, 64]))
            runner = FakeLatentRunner(0.1)
            engine = make_engine(config, runner)
            groups = []
            for _ in range(rng.randint(1, 4)):
                streams = [([rng.randrange(1, VOCAB) for _ in range(rng.randint(1, 9))], random_latent_sp(rng))
                           for _ in range(rng.randint(2, 4))]
                engine.scheduler.add_group([Sequence(p, sp) for p, sp in streams])
                groups.append(streams)
            seqs = list(engine.scheduler.waiting)
            outputs, steps = {}, 0
            while not engine.is_finished():
                out, _ = engine.step()
                outputs.update(out)
                check_state(self, engine, [q for q in seqs if not q.is_finished])
                steps += 1
            check_lockstep(self, runner)
            self.assertFalse(runner.latent_inputs)
            it = iter(seqs)
            for streams in groups:
                for prompt, sp in streams:
                    out = outputs[next(it).seq_id]
                    text, num_latent, shadow = expected_latent(prompt, sp, 0.1)
                    self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]),
                                     (text, num_latent, shadow))


class LatentBookkeepingTests(unittest.TestCase):

    def setUp(self):
        Sequence.block_size = 4

    def run_one(self, prompt, sp, script=None, p_eos=0.0, num_blocks=64):
        runner = FakeLatentRunner(p_eos, script)
        engine = make_engine(base.make_config(4, num_blocks, 4, 64), runner)
        (out,), = run_engine(self, engine, [([prompt], sp)])[0]
        self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]),
                         expected_latent(prompt, sp, p_eos, script))
        return out, runner

    def test_placeholders_never_returned_eos_checked_or_counted(self):
        sp = SamplingParams(max_tokens=2, ignore_eos=True, latent_steps=5)
        out, runner = self.run_one([1, 2, 3], sp)
        self.assertEqual(out["num_latent_steps"], 5)
        self.assertEqual(len(out["token_ids"]), 2)                       # max_tokens counts text tokens only
        self.assertNotIn(LATENT_TOKEN, out["token_ids"])
        self.assertEqual(runner.stats["latent rows"], 5)
        # every decode result is EOS: latent steps (not sampled) cannot end the sequence; the first text token does
        out, _ = self.run_one([1, 2, 3], SamplingParams(max_tokens=9, latent_steps=4), p_eos=1.0)
        self.assertEqual((out["token_ids"], out["num_latent_steps"]), ([EOS], 4))

    def test_eos_decoded_at_a_latent_step_is_a_shadow_token(self):
        sp = SamplingParams(max_tokens=9, latent_steps=4, latent_until=[7])
        out, _ = self.run_one([1, 2, 3], sp, p_eos=1.0)
        self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]), ([EOS], 4, [EOS] * 4))

    def test_suffix_is_forced_in_order_after_the_latent_steps(self):
        sp = SamplingParams(max_tokens=6, latent_steps=3, latent_suffix=[EOS, 31, 32])
        script = [9, 9, 9, 11, 12, 13, 21, 22, 23, 24]
        out, runner = self.run_one([1, 2, 3], sp, script)
        seq_id = next(iter(runner.decode_inputs))
        # inputs: 3 latent steps, then the suffix (its decoded 11, 12, 13 are dropped), then the decoded 21, 22
        self.assertEqual(runner.decode_inputs[seq_id], [LATENT_TOKEN] * 3 + [EOS, 31, 32, 21, 22])
        self.assertEqual(out["token_ids"], [EOS, 31, 32, 21, 22, 23])   # a forced EOS does not end the sequence
        self.assertEqual(out["latent_shadow_token_ids"], [])

    def test_suffix_without_latent_steps(self):
        out, runner = self.run_one([1, 2], SamplingParams(max_tokens=4, ignore_eos=True, latent_suffix=[30, 31]),
                                   [5, 6, 7, 8, 9])
        self.assertEqual((out["token_ids"], out["num_latent_steps"]), ([30, 31, 7, 8], 0))

    def test_latent_until_stops_latent_mode(self):
        sp = SamplingParams(max_tokens=3, ignore_eos=True, latent_steps=10, latent_suffix=[31], latent_until=[7])
        out, runner = self.run_one([1, 2, 3], sp, [3, EOS, 7, 9, 10, 11, 12])
        # decided 3 and EOS at latent positions (shadow), then 7: fed as text, no suffix after it
        self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]), ([7, 9, 10], 2, [3, EOS]))
        self.assertEqual(runner.decode_inputs[next(iter(runner.decode_inputs))], [LATENT_TOKEN, LATENT_TOKEN, 7, 9])

    def test_latent_until_at_the_first_decision(self):
        sp = SamplingParams(max_tokens=2, ignore_eos=True, latent_steps=10, latent_until=[7])
        out, _ = self.run_one([1, 2, 3], sp, [7, 8, 9])
        self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]), ([7, 8], 0, []))

    def test_latent_until_cap_falls_back_to_suffix_or_text(self):
        with_suffix = SamplingParams(max_tokens=4, ignore_eos=True, latent_steps=2, latent_suffix=[31, 32], latent_until=[7])
        out, _ = self.run_one([1, 2, 3], with_suffix, [3, 4, 7, 7, 8, 9])
        # after the cap, 7 is an ordinary token: decided at the forced positions (dropped), then text
        self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]), ([31, 32, 8, 9], 2, [3, 4]))
        no_suffix = SamplingParams(max_tokens=3, ignore_eos=True, latent_steps=2, latent_until=[7])
        out, _ = self.run_one([1, 2, 3], no_suffix, [3, 4, 7, 8, 9])
        self.assertEqual((out["token_ids"], out["num_latent_steps"], out["latent_shadow_token_ids"]), ([7, 8, 9], 2, [3, 4]))

    def test_kv_positions_and_blocks(self):
        sp = SamplingParams(max_tokens=3, ignore_eos=True, latent_steps=6, latent_suffix=[31])
        engine = make_engine(base.make_config(4, 64, 4, 64), FakeLatentRunner())
        engine.add_group([[1, 2, 3, 4, 5]], sp)
        seq = engine.scheduler.waiting[0]
        positions = []
        while not engine.is_finished():
            seqs, is_prefill = engine.scheduler.schedule()
            if not is_prefill:
                positions.append(len(seq) - 1)    # the runner's position and slot for this row
                self.assertEqual(len(seq.block_table), base.ceil_div(len(seq), 4))
            engine.scheduler.postprocess(seqs, engine.model_runner.call("run", seqs, is_prefill), is_prefill)
        # prompt 5, then 6 latent positions and 3 text tokens (1 forced, 2 sampled); the last one is never fed
        self.assertEqual(positions, list(range(5, 5 + 6 + 2)))
        self.assertEqual(len(seq), 14)
        self.assertEqual(seq.token_ids[5:11], [LATENT_TOKEN] * 6)

    def test_latent_blocks_are_never_hashed_or_shared(self):
        runner = FakeLatentRunner()
        engine = make_engine(base.make_config(4, 64, 8, 64), runner)
        prompt = list(range(1, 11))    # blocks [1..4] [5..8] [9, 10, then latent]
        sp = SamplingParams(max_tokens=8, ignore_eos=True, latent_steps=6)
        (a,), = run_engine(self, engine, [([prompt], sp)])[0]
        bm = engine.scheduler.block_manager
        hashed = [bm.blocks[b].token_ids for h, b in bm.hash_to_block_id.items() if bm.blocks[b].hash == h]
        self.assertEqual(sorted(hashed), [[1, 2, 3, 4], [5, 6, 7, 8]])    # only the full prompt blocks
        # a prompt equal to the first sequence's text after its latent steps gets no cache hit
        probe = Sequence(a["token_ids"] + [1])
        self.assertEqual(bm.can_allocate(probe), 0)
        # the same prompt again hits the two prompt blocks only
        self.assertEqual(bm.can_allocate(Sequence(prompt)), 2)

    def test_preempting_a_latent_sequence_raises(self):
        sp = SamplingParams(max_tokens=8, ignore_eos=True, latent_steps=4)
        engine = make_engine(base.make_config(2, 8, 4, 64), FakeLatentRunner())
        engine.add_group([[1, 2]], sp)
        engine.add_group([[3, 4]], sp)
        with self.assertRaisesRegex(RuntimeError, "cannot preempt a sequence with latent positions"):
            while not engine.is_finished():
                engine.step()

    def test_preempting_a_sequence_without_latent_positions_still_works(self):
        sp = SamplingParams(max_tokens=7, ignore_eos=True, latent_suffix=[30, 31])    # forced tokens are real tokens
        runner = FakeLatentRunner()
        engine = make_engine(base.make_config(2, 10, 4, 64), runner)
        groups = [([[1, 2], [3, 4]], sp), ([[5, 6], [7, 8]], sp)]
        outputs, _ = run_engine(self, engine, groups)
        for (prompts, _), outs in zip(groups, outputs):
            for prompt, out in zip(prompts, outs):
                self.assertEqual(out["token_ids"], expected_latent(prompt, sp, 0.0)[0])
        self.assertGreater(sum(1 for b in runner.decode_batches for *_, m in b if m == "forced"), 0)

    def test_pickle_carries_latent_fields(self):
        seq = Sequence([1, 2, 3], SamplingParams(latent_steps=5, latent_until=[7]))
        seq.append_output(4)
        seq.is_prefill = False
        copy = pickle.loads(pickle.dumps(seq))
        self.assertEqual((copy.last_token, copy.latent_steps, copy.latent_until, copy.num_latent_tokens, copy.latent_stopped),
                         (LATENT_TOKEN, 5, [7], 1, False))
        self.assertTrue(copy.in_latent_mode)

    def test_existing_sampling_params_calls_unchanged(self):
        sp = SamplingParams(0.5, 32, True, 5, 0.9)
        self.assertEqual((sp.latent_steps, sp.latent_suffix, sp.latent_until), (0, None, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
