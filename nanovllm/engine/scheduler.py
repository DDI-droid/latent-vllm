from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceGroup, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    """Schedules groups of streams; a plain request is a group of one.

    A group is admitted as a unit (KV blocks for all members), then its members prefill freely,
    chunked and in different steps. It joins `running` once its last member has prefilled.
    Each decode step takes whole groups: all unfinished members, contiguous and in stream order,
    so each makes its token k in the same step. Preemption is per whole group, and a finished
    member keeps its KV blocks until every member of its group has finished.
    """

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()         # members still to prefill, groups contiguous
        self.running: deque[SequenceGroup] = deque()    # fully prefilled groups, oldest first

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.add_group([seq])

    def add_group(self, seqs: list[Sequence]) -> SequenceGroup:
        assert 1 <= len(seqs) <= self.max_num_seqs, "a group must fit in one decode batch (max_num_seqs)"
        group = SequenceGroup(seqs)
        self.waiting.extend(seqs)
        return group

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:    # its group is not admitted yet
                num_cached_blocks = self.can_admit(seq, len(scheduled_seqs))
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.admit(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                self.waiting.popleft()
                if not seq.is_finished:    # a finished member only rebuilds its KV after a preemption
                    seq.status = SequenceStatus.RUNNING
                if not self.waiting or self.waiting[0].group is not seq.group:
                    self.running.append(seq.group)    # all members prefilled: the group may decode
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode: whole groups, so every unfinished member makes its token k in this step
        scheduled_groups = []
        while self.running:
            group = self.running.popleft()
            seqs = group.unfinished_seqs
            if len(scheduled_seqs) + len(seqs) > self.max_num_seqs:
                self.running.appendleft(group)
                break
            while not self.block_manager.can_append(*seqs):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(group)
                    break
            else:
                for seq in seqs:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    seq.decode_step = seq.num_tokens - seq.num_prompt_tokens
                    self.block_manager.may_append(seq)
                scheduled_seqs.extend(seqs)
                scheduled_groups.append(group)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_groups))
        return scheduled_seqs, False

    def can_admit(self, seq: Sequence, num_scheduled_seqs: int) -> int:
        """Whether seq's group can start now: room for all members in this batch and KV blocks for
        all their tokens. Returns seq's prefix-cached block count, or -1. Prefix-cache hits count
        only for seq itself, since its new blocks may evict cached blocks the other members hit."""
        group = seq.group
        if num_scheduled_seqs + len(group) > self.max_num_seqs:
            return -1
        num_reserved_blocks = sum(s.num_blocks for s in group.seqs if s is not seq)
        return self.block_manager.can_allocate(seq, num_reserved_blocks)

    def admit(self, seq: Sequence, num_cached_blocks: int):
        self.block_manager.allocate(seq, num_cached_blocks)
        for s in seq.group.seqs:
            if s is not seq:
                num_cached_blocks = self.block_manager.can_allocate(s)
                assert num_cached_blocks != -1
                self.block_manager.allocate(s, num_cached_blocks)

    def preempt(self, group: SequenceGroup):
        if any(seq.num_latent_tokens for seq in group.seqs):
            raise RuntimeError("cannot preempt a sequence with latent positions: their KV cannot be recomputed from "
                               "token ids. Give the KV cache more blocks or run fewer sequences at once.")
        # finished members go first, so their KV is rebuilt before the group can decode or finish
        for seq in reversed(sorted(group.seqs, key=lambda s: not s.is_finished)):
            if not seq.is_finished:
                seq.status = SequenceStatus.WAITING
            seq.is_prefill = True
            self.block_manager.deallocate(seq)
            self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool) -> list[SequenceGroup]:
        finished_groups = []
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.is_finished or (is_prefill and seq.num_cached_tokens < seq.num_tokens):
                continue
            sampled = seq.append_output(token_id)    # False for a latent step or a forced latent_suffix token
            if (sampled and not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                if seq.group.is_finished:
                    finished_groups.append(seq.group)
        for group in finished_groups:    # a finished member's KV is freed only with its whole group
            for seq in group.seqs:
                self.block_manager.deallocate(seq)
            self.running.remove(group)
        return finished_groups
