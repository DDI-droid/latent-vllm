"""CPU tests for the lockstep group scheduler. No torch, no model, no GPU: the scheduler is driven
with fake token outputs. From the repo root:

    python -m unittest discover -s tests -v        (or: pytest tests)

LATENT_TEST_WORKLOADS sets the number of random workloads per randomized test (default 1000).
"""
import importlib
import os
import pickle
import random
import sys
import types
import unittest
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _FakeTqdm:
    def __init__(self, *args, **kwargs): pass
    def set_postfix(self, *args, **kwargs): pass
    def update(self, n=1): pass
    def close(self): pass


def _stub_if_missing(name, **attrs):
    try:
        importlib.import_module(name)
    except Exception:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


# Load the engine without nanovllm/__init__.py (it imports the model stack) and stub what a
# CPU-only Python lacks. Nothing here touches torch or a GPU.
if "nanovllm" not in sys.modules:
    _pkg = types.ModuleType("nanovllm")
    _pkg.__path__ = [str(ROOT / "nanovllm")]
    sys.modules["nanovllm"] = _pkg
_stub_if_missing("transformers", AutoConfig=type("AutoConfig", (), {}), AutoTokenizer=type("AutoTokenizer", (), {}))
_stub_if_missing("tqdm")
_stub_if_missing("tqdm.auto", tqdm=_FakeTqdm)
_stub_if_missing("torch")
_stub_if_missing("torch.multiprocessing")
_stub_if_missing("nanovllm.engine.model_runner", ModelRunner=None)

from nanovllm.config import Config  # noqa: E402
from nanovllm.engine.block_manager import BlockManager  # noqa: E402
from nanovllm.engine.llm_engine import LLMEngine  # noqa: E402
from nanovllm.engine.scheduler import Scheduler  # noqa: E402
from nanovllm.engine.sequence import Sequence, SequenceGroup, SequenceStatus  # noqa: E402
from nanovllm.sampling_params import SamplingParams  # noqa: E402

NUM_WORKLOADS = int(os.environ.get("LATENT_TEST_WORKLOADS", "1000"))
EOS = 0
VOCAB = 40


# ---- Reference: upstream nano-vllm scheduler, verbatim from upstream/main (GeeeekExplorer/nano-vllm
# @ bb823b3) nanovllm/engine/scheduler.py. Only the class name is changed. ----

class UpstreamScheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

# ---- end of reference ----


def fake_token(token_ids, p_eos):
    """The fake model: the next token is a fixed function of the sequence so far, so outputs cannot
    depend on how a sequence was batched, chunked or preempted."""
    rng = random.Random(hash(tuple(token_ids)))
    return EOS if rng.random() < p_eos else rng.randrange(1, VOCAB)


def expected_completion(prompt, sp, p_eos):
    token_ids = list(prompt)
    while True:
        token_ids.append(fake_token(token_ids, p_eos))
        if (not sp.ignore_eos and token_ids[-1] == EOS) or len(token_ids) - len(prompt) == sp.max_tokens:
            return token_ids[len(prompt):]


def make_config(block_size, num_blocks, max_num_seqs, max_num_batched_tokens):
    return SimpleNamespace(max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens, eos=EOS,
                           kvcache_block_size=block_size, num_kvcache_blocks=num_blocks)


def ceil_div(a, b):
    return -(-a // b)


def random_workload(rng, max_group_size):
    """Small blocks, small token budgets and a tight KV pool, so chunked prefill and preemption happen.
    Prompts share a system prefix and a per-group context, to exercise the prefix cache."""
    bs = rng.choice([2, 4, 8])
    system = [rng.randrange(1, VOCAB) for _ in range(rng.randrange(3 * bs))]
    groups = []    # (arrival step, [(prompt, sampling params)] in stream order)
    for _ in range(rng.randint(1, 10)):
        context = [rng.randrange(1, VOCAB) for _ in range(rng.randrange(2 * bs))]
        streams = []
        for _ in range(rng.randint(1, max_group_size)):
            prompt = (system if rng.random() < 0.5 else []) + (context if rng.random() < 0.7 else [])
            prompt = prompt + [rng.randrange(1, VOCAB) for _ in range(rng.randint(0 if prompt else 1, 12))]
            streams.append((prompt, SamplingParams(max_tokens=rng.randint(1, 24), ignore_eos=rng.random() < 0.3)))
        groups.append((0 if rng.random() < 0.7 else rng.randint(1, 30), streams))
    footprint = max(sum(ceil_div(len(p) + sp.max_tokens, bs) for p, sp in streams) for _, streams in groups)
    largest = max(len(streams) for _, streams in groups)
    config = make_config(bs, footprint + rng.randint(0, footprint), rng.randint(largest, largest + 4),
                         rng.choice([rng.randint(1, 8), rng.randint(8, 64)]))
    return config, groups, rng.choice([0.0, 0.05, 0.2])


class Harness:
    """Steps a scheduler with the fake model. With check=True it verifies the group invariants every step."""

    def __init__(self, sched, p_eos=0.0, check=True):
        self.sched, self.p_eos, self.check = sched, p_eos, check
        Sequence.block_size = sched.block_size
        self.bm = sched.block_manager
        self.num_blocks = len(self.bm.blocks)
        self.names = {}               # id(seq) -> (name, stream index), for traces
        self.live = []                # groups added and not yet returned
        self.returned = []            # group ids, in the order their groups were returned
        self.last_k = {}              # group id -> k of its latest decode step
        self.preempted = Counter()    # group id -> preemptions since its latest decode step
        self.preempted_ids = []
        self.stats = Counter()
        allocate = self.bm.allocate

        def counting_allocate(seq, num_cached_blocks):
            self.stats["prefix-cache block hits"] += num_cached_blocks
            allocate(seq, num_cached_blocks)
        self.bm.allocate = counting_allocate

    def add(self, seqs, name=None):
        for i, seq in enumerate(seqs):
            self.names[id(seq)] = (name, i)
        if isinstance(self.sched, UpstreamScheduler):
            assert len(seqs) == 1
            self.sched.add(seqs[0])
            return None
        group = self.sched.add_group(seqs)
        self.live.append(group)
        return group

    def step(self):
        s = self.sched
        running_before = list(s.running)
        batch, is_prefill = s.schedule()
        rows = tuple((self.names[id(q)], q.num_scheduled_tokens, q.num_cached_tokens, tuple(q.block_table)) for q in batch)
        if self.check:
            self.check_schedule(batch, is_prefill, running_before)
        ret = s.postprocess(batch, [fake_token(q.token_ids, self.p_eos) for q in batch], is_prefill)
        if ret is None:    # upstream: LLMEngine.step reports the batch's finished sequences
            finished = [self.names[id(q)] for q in batch if q.is_finished]
        else:              # ours: LLMEngine.step reports every member of each finished group
            finished = [self.names[id(q)] for g in ret for q in g.seqs]
        if self.check:
            self.check_postprocess(ret)
        return is_prefill, rows, tuple(finished), tuple(self.bm.free_block_ids)

    def run(self):
        trace = []
        while not self.sched.is_finished():
            trace.append(self.step())
            assert len(trace) < 100_000
        if self.check:
            self.check_drained()
        return trace

    # -- invariants --

    def check_schedule(self, batch, is_prefill, running_before):
        s, bs = self.sched, self.sched.block_size
        assert 0 < len(batch) <= s.max_num_seqs
        waiting = list(s.waiting)
        in_waiting = {id(q) for q in waiting}
        for g in running_before:    # preemption: the whole group, back to waiting, no blocks left
            if g in s.running:
                continue
            assert not is_prefill
            members = [q for q in waiting if q.group is g]
            start = waiting.index(members[0])
            assert waiting[start:start + len(g)] == members, "preempted group is contiguous in waiting"
            assert members == sorted(g.seqs, key=lambda q: not q.is_finished), "finished members first, stream order"
            assert all(not q.block_table and q.is_prefill for q in members), "all members deallocated together"
            assert all(q.is_finished or q.status == SequenceStatus.WAITING for q in members)
            self.preempted[g.group_id] += 1
            self.preempted_ids.append(g.group_id)
            self.stats["preempted groups"] += 1
            self.stats["preempted groups holding a finished member"] += any(q.is_finished for q in g.seqs)
        if is_prefill:
            assert sum(q.num_scheduled_tokens for q in batch) <= s.max_num_batched_tokens
            for q in batch:
                assert q.num_scheduled_tokens > 0
                assert all(m.block_table for m in q.group.seqs), "a group is admitted as a unit"
                assert len(q.block_table) == ceil_div(q.num_tokens, bs)
                self.stats["chunked prefill chunks"] += q.num_cached_tokens + q.num_scheduled_tokens < q.num_tokens
                self.stats["finished-member KV rebuilds"] += q.is_finished
            self.stats["prefill steps"] += 1
            return
        runs = []
        for q in batch:
            if runs and runs[-1][0] is q.group:
                runs[-1][1].append(q)
            else:
                runs.append((q.group, [q]))
        assert len({id(g) for g, _ in runs}) == len(runs), "a group's rows are contiguous"
        for g, rows in runs:
            assert rows == g.unfinished_seqs, "all unfinished members, in stream order"
            assert not any(id(m) in in_waiting for m in g.seqs), "no decode before every member prefilled"
            assert all(m.block_table for m in g.seqs), "finished members still hold their KV"
            k = rows[0].decode_step
            assert all(q.decode_step == k == q.num_completion_tokens for q in rows), "same decode index k"
            assert all(q.num_scheduled_tokens == 1 and not q.is_prefill for q in rows)
            assert all(q.num_cached_tokens == q.num_tokens - 1 for q in rows)
            assert all(len(q.block_table) == ceil_div(len(q), bs) for q in rows)
            # k advances by one per decode step; a preemption's recompute prefill makes one token
            assert k == self.last_k.get(g.group_id, 0) + 1 + self.preempted.pop(g.group_id, 0)
            self.last_k[g.group_id] = k
            self.stats["decode rows"] += len(rows)
            self.stats["group decodes with a finished member"] += len(rows) < len(g)
        self.stats["decode steps"] += 1

    def check_postprocess(self, ret):
        for g in ret:
            assert g in self.live and g.group_id not in self.returned, "each group is returned once"
            assert g.is_finished and all(not q.block_table for q in g.seqs), "freed with its whole group"
            assert g not in self.sched.running and not any(q.group is g for q in self.sched.waiting)
            self.live.remove(g)
            self.returned.append(g.group_id)
            self.stats["groups returned"] += 1
        self.check_state()

    def check_state(self):
        s, bm, bs = self.sched, self.bm, self.sched.block_size
        waiting, running = list(s.waiting), list(s.running)
        gids = [q.group_id for q in waiting]
        starts = [gid for i, gid in enumerate(gids) if i == 0 or gids[i - 1] != gid]
        assert len(starts) == len(set(starts)), "groups are contiguous in waiting"
        admitted = [q for q in waiting if q.block_table]
        assert waiting[:len(admitted)] == admitted and len({q.group_id for q in admitted}) <= 1, \
            "only the group at the head of waiting can be admitted and still prefilling"
        assert len({id(g) for g in running}) == len(running) and not set(gids) & {g.group_id for g in running}
        in_waiting = {id(q) for q in waiting}
        for g in self.live:
            assert not g.is_finished, "a finished group is returned in the step it finishes"
            held = [bool(q.block_table) for q in g.seqs]
            assert all(held) or not any(held), "admission and preemption are all-or-nothing"
            for q in g.seqs:
                if id(q) in in_waiting:
                    assert not q.block_table or len(q.block_table) == ceil_div(q.num_tokens, bs)
                else:    # prefilled: holds KV for every token but at most the last, finished or not
                    assert q.block_table and q.num_cached_tokens >= q.num_tokens - 1
                    assert len(q.block_table) == ceil_div(q.num_cached_tokens, bs)
        for g in running:
            assert g in self.live and g.unfinished_seqs
            assert not any(id(q) in in_waiting for q in g.seqs), "a running group is fully prefilled"
            assert all(q.status == SequenceStatus.RUNNING for q in g.unfinished_seqs)
            self.stats["finished members holding KV (member-steps)"] += len(g) - len(g.unfinished_seqs)
        refs = Counter(b for g in self.live for q in g.seqs for b in q.block_table)
        assert set(refs) == bm.used_block_ids, "used blocks are exactly those of live sequences"
        assert all(bm.blocks[b].ref_count == n for b, n in refs.items())
        assert len(bm.free_block_ids) + len(bm.used_block_ids) == self.num_blocks
        assert not set(bm.free_block_ids) & bm.used_block_ids

    def check_drained(self):
        assert not self.live and self.sched.is_finished()
        assert len(self.bm.free_block_ids) == self.num_blocks and not self.bm.used_block_ids, "block leak"
        assert all(b.ref_count == 0 for b in self.bm.blocks)


def run_workload(harness, groups):
    """Submits each group at its arrival step and runs to completion. Returns the trace and the
    sequences of each group."""
    order = deque(sorted(range(len(groups)), key=lambda i: groups[i][0]))
    seqs_of, trace, step = {}, [], 0
    while order or not harness.sched.is_finished():
        while order and groups[order[0]][0] <= step:
            gi = order.popleft()
            seqs_of[gi] = [Sequence(prompt, sp) for prompt, sp in groups[gi][1]]
            harness.add(seqs_of[gi], name=gi)
        if not harness.sched.is_finished():
            trace.append(harness.step())
        step += 1
        assert step < 100_000
    if harness.check:
        harness.check_drained()
    return trace, seqs_of


class RandomWorkloadTests(unittest.TestCase):

    def test_group_invariants_on_random_workloads(self):
        totals = Counter()
        for i in range(NUM_WORKLOADS):
            rng = random.Random(1000 + i)
            config, groups, p_eos = random_workload(rng, max_group_size=4)
            harness = Harness(Scheduler(config), p_eos)
            _, seqs_of = run_workload(harness, groups)
            self.assertEqual(sorted(harness.returned), sorted(q[0].group_id for q in seqs_of.values()))
            for gi, (_, streams) in enumerate(groups):
                for seq, (prompt, sp) in zip(seqs_of[gi], streams):
                    self.assertEqual(seq.completion_token_ids, expected_completion(prompt, sp, p_eos))
            totals += harness.stats
        print(f"\n[group invariants] {NUM_WORKLOADS} workloads: {dict(totals)}")
        for key in ["preempted groups", "preempted groups holding a finished member", "finished-member KV rebuilds",
                    "chunked prefill chunks", "group decodes with a finished member", "decode steps",
                    "prefix-cache block hits"]:
            self.assertGreater(totals[key], 0, f"random workloads never exercised: {key}")

    def test_size_one_groups_match_upstream(self):
        totals = Counter()
        for i in range(NUM_WORKLOADS):
            rng = random.Random(5000 + i)
            config, groups, p_eos = random_workload(rng, max_group_size=1)
            ref_trace, _ = run_workload(Harness(UpstreamScheduler(config), p_eos, check=False), groups)
            harness = Harness(Scheduler(config), p_eos)
            new_trace, _ = run_workload(harness, groups)
            self.assertEqual(new_trace, ref_trace, f"workload {i}: schedule differs from upstream")
            totals += harness.stats
            totals["steps compared"] += len(ref_trace)
        print(f"\n[upstream equivalence] {NUM_WORKLOADS} workloads: {dict(totals)}")
        for key in ["preempted groups", "chunked prefill chunks", "decode steps", "prefix-cache block hits"]:
            self.assertGreater(totals[key], 0, f"random workloads never exercised: {key}")


class GroupSchedulerTests(unittest.TestCase):

    def setUp(self):
        Sequence.block_size = 4

    def test_group_must_fit_max_num_seqs(self):
        sched = Scheduler(make_config(4, 16, max_num_seqs=2, max_num_batched_tokens=64))
        with self.assertRaises(AssertionError):
            sched.add_group([Sequence([1, 2]) for _ in range(3)])

    def test_admission_is_all_or_nothing(self):
        harness = Harness(Scheduler(make_config(4, 6, max_num_seqs=8, max_num_batched_tokens=64)))
        sp = SamplingParams(max_tokens=4, ignore_eos=True)
        a = harness.add([Sequence(list(range(1, 9)), sp) for _ in range(2)])     # 2 blocks each now, 3 at the end
        b = harness.add([Sequence(list(range(11, 19)), sp) for _ in range(2)])
        is_prefill, rows, _, _ = harness.step()
        self.assertTrue(is_prefill)
        self.assertEqual([r[0] for r in rows], [(None, 0), (None, 1)])          # only A's members
        self.assertTrue(all(q.block_table for q in a.seqs))
        self.assertFalse(any(q.block_table for q in b.seqs))                      # 2 free blocks < 4 needed
        harness.run()
        self.assertEqual(harness.returned, [a.group_id, b.group_id])

    def test_decode_waits_for_chunked_prefill_of_every_member(self):
        harness = Harness(Scheduler(make_config(4, 32, max_num_seqs=4, max_num_batched_tokens=4)))
        sp = SamplingParams(max_tokens=3, ignore_eos=True)
        g = harness.add([Sequence([1, 2], sp), Sequence(list(range(1, 18)), sp), Sequence([5, 6, 7], sp)])
        steps = harness.run()
        first_decode = next(i for i, step in enumerate(steps) if not step[0])
        self.assertTrue(all(step[0] for step in steps[:first_decode]))
        self.assertGreater(first_decode, 5)                                       # 22 prompt tokens, 4 per step
        self.assertEqual([r[0][1] for r in steps[first_decode][1]], [0, 1, 2])
        self.assertEqual(harness.last_k[g.group_id], 2)                          # tokens 2 and 3 in decode steps k=1, 2

    def test_finished_member_keeps_kv_until_group_finishes(self):
        harness = Harness(Scheduler(make_config(4, 32, max_num_seqs=4, max_num_batched_tokens=64)))
        early = Sequence([1, 2, 3], SamplingParams(max_tokens=2, ignore_eos=True))
        late = Sequence([4, 5, 6, 7, 8], SamplingParams(max_tokens=9, ignore_eos=True))
        g = harness.add([early, late])
        while not early.is_finished:
            harness.step()
        kv = list(early.block_table)
        self.assertTrue(kv)
        while not g.is_finished:
            self.assertEqual(early.block_table, kv)
            is_prefill, rows, finished, _ = harness.step()
            self.assertFalse(is_prefill)
            self.assertEqual([r[0][1] for r in rows], [1])                        # only the unfinished stream
        self.assertEqual(finished, ((None, 0), (None, 1)))                       # outputs returned together
        self.assertFalse(early.block_table or late.block_table)
        harness.check_drained()

    def test_preemption_takes_the_last_admitted_group(self):
        harness = Harness(Scheduler(make_config(2, 10, max_num_seqs=4, max_num_batched_tokens=64)))
        sp = SamplingParams(max_tokens=7, ignore_eos=True)
        a = harness.add([Sequence([1, 2], sp), Sequence([3, 4], sp)])            # 5 blocks each group at the end
        b = harness.add([Sequence([5, 6], sp), Sequence([7, 8], sp)])
        harness.run()
        self.assertTrue(harness.preempted_ids)
        self.assertEqual(set(harness.preempted_ids), {b.group_id})
        for q in a.seqs + b.seqs:
            self.assertEqual(q.completion_token_ids, expected_completion(q.prompt_token_ids, sp, 0.0))

    def test_preempted_finished_member_rebuilds_kv(self):
        harness = Harness(Scheduler(make_config(2, 10, max_num_seqs=4, max_num_batched_tokens=64)))
        long = SamplingParams(max_tokens=12, ignore_eos=True)
        a = harness.add([Sequence([1, 2], long)])
        b0 = Sequence([3, 4], SamplingParams(max_tokens=1, ignore_eos=True))     # finishes on its prefill token
        b = harness.add([b0, Sequence([5, 6], long)])
        harness.run()
        self.assertIn(b.group_id, harness.preempted_ids)
        self.assertGreater(harness.stats["finished-member KV rebuilds"], 0)
        self.assertEqual(len(b0.completion_token_ids), 1)
        self.assertEqual(harness.returned, [a.group_id, b.group_id])

    def test_sequence_pickle_carries_group_fields(self):
        seqs = [Sequence([1, 2, 3]), Sequence([4, 5])]
        group = SequenceGroup(seqs)
        seqs[1].decode_step = 7
        copy = pickle.loads(pickle.dumps(seqs[1]))
        self.assertEqual((copy.group_id, copy.stream_idx, copy.decode_step), (group.group_id, 1, 7))
        self.assertEqual(copy.token_ids, [4, 5])
        seqs[1].is_prefill = False
        copy = pickle.loads(pickle.dumps(seqs[1]))
        self.assertEqual((copy.last_token, copy.token_ids, copy.stream_idx), (5, [], 1))


class FakeRunner:

    def __init__(self, p_eos):
        self.p_eos = p_eos
        self.decode_batches = []

    def call(self, method, seqs, is_prefill):
        assert method == "run"
        if not is_prefill:
            self.decode_batches.append([(q.group_id, q.stream_idx, q.decode_step) for q in seqs])
        return [fake_token(q.token_ids, self.p_eos) for q in seqs]


class FakeTokenizer:

    def encode(self, text):
        return [1 + ord(c) % (VOCAB - 1) for c in text]

    def decode(self, token_ids):
        return " ".join(map(str, token_ids))


def make_engine(config, p_eos):
    Sequence.block_size = config.kvcache_block_size
    engine = LLMEngine.__new__(LLMEngine)    # skips __init__: no model, no GPU, no tokenizer files
    engine.scheduler = Scheduler(config)
    engine.model_runner = FakeRunner(p_eos)
    engine.tokenizer = FakeTokenizer()
    return engine


class EngineTests(unittest.TestCase):

    def expected(self, prompt, sp, p_eos):
        ids = FakeTokenizer().encode(prompt) if isinstance(prompt, str) else prompt
        out = expected_completion(ids, sp, p_eos)
        return {"text": FakeTokenizer().decode(out), "token_ids": out, "num_latent_steps": 0, "latent_shadow_token_ids": []}

    def test_generate_matches_fake_model(self):
        for num_blocks in [64, 12]:    # roomy pool, then one that forces preemption
            engine = make_engine(make_config(4, num_blocks, max_num_seqs=4, max_num_batched_tokens=16), 0.1)
            prompts = ["hello there", [3, 4, 5, 6, 7], "a much longer prompt, chunked", [9]]
            sps = [SamplingParams(max_tokens=n, ignore_eos=n % 2 == 0) for n in [5, 12, 9, 16]]
            outputs = engine.generate(prompts, sps, use_tqdm=False)
            self.assertEqual(outputs, [self.expected(p, sp, 0.1) for p, sp in zip(prompts, sps)])
            shared = engine.generate(prompts, sps[0], use_tqdm=False)
            self.assertEqual(shared, [self.expected(p, sps[0], 0.1) for p in prompts])

    def test_generate_groups(self):
        for num_blocks in [96, 24]:
            engine = make_engine(make_config(4, num_blocks, max_num_seqs=6, max_num_batched_tokens=16), 0.1)
            groups = [["solve: 2+2", "check: 2+2", "critic"], [[1, 2, 3]], ["a", "bb", "ccc", "dddd"], ["x", "y"]]
            sps = [SamplingParams(max_tokens=n, ignore_eos=n == 10) for n in [8, 10, 6, 12]]
            outputs = engine.generate_groups(groups, sps, use_tqdm=False)
            self.assertEqual(outputs, [[self.expected(p, sp, 0.1) for p in g] for g, sp in zip(groups, sps)])
            for batch in engine.model_runner.decode_batches:    # rows of a group: contiguous, stream order, one k
                by_group = {}
                for gid, stream, k in batch:
                    by_group.setdefault(gid, []).append((stream, k))
                order = [gid for i, (gid, _, _) in enumerate(batch) if i == 0 or batch[i - 1][0] != gid]
                self.assertEqual(len(order), len(by_group))
                for rows in by_group.values():
                    self.assertEqual([s for s, _ in rows], sorted(s for s, _ in rows))
                    self.assertEqual(len({k for _, k in rows}), 1)
            self.assertTrue(engine.is_finished())
            self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), num_blocks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
