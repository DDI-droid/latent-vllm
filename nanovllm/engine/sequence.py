from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams

LATENT_TOKEN = -1    # token id at a latent position: it holds a KV slot and is never returned, hashed or embedded


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.top_k = sampling_params.top_k
        self.top_p = sampling_params.top_p
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.group = None       # set by SequenceGroup
        self.group_id = -1
        self.stream_idx = 0
        self.decode_step = 0    # k of the latest decode step: it made position k after the prefill one
        self.latent_steps = sampling_params.latent_steps
        self.latent_suffix = list(sampling_params.latent_suffix or [])
        self.latent_until = list(sampling_params.latent_until or [])
        self.num_latent_tokens = 0       # latent positions, right after the prompt
        self.num_forced_tokens = 0       # latent_suffix tokens fed so far
        self.latent_stopped = False      # a latent_until token ended latent mode
        self.latent_shadow_token_ids = []    # with latent_until: the token decoded at each latent position, not fed

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):    # text tokens after the prompt: latent positions do not count
        return self.num_tokens - self.num_prompt_tokens - self.num_latent_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens + self.num_latent_tokens:]

    @property
    def in_latent_mode(self):    # the next position is a latent step, unless a latent_until token is decoded now
        return not self.latent_stopped and self.num_latent_tokens < self.latent_steps

    @property
    def needs_logits(self):    # the token decoded now is used: at a latent step only to look for latent_until,
        if self.in_latent_mode:    # and not at all where a forced latent_suffix token is the next input
            return bool(self.latent_until)
        return self.latent_stopped or self.num_forced_tokens >= len(self.latent_suffix)

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def append_output(self, token_id: int) -> bool:
        """Appends the input of the next position, given the token sampled at the current one: a latent step,
        then a forced latent_suffix token, then the token itself. Returns whether the token itself was appended."""
        if self.in_latent_mode:
            if token_id not in self.latent_until:    # without latent_until, token_id is LATENT_TOKEN (not sampled)
                if self.latent_until:
                    self.latent_shadow_token_ids.append(token_id)
                self.num_latent_tokens += 1
                self.append_token(LATENT_TOKEN)
                return False
            self.latent_stopped = True    # the model ended latent mode itself: no suffix, the token is fed
        elif not self.latent_stopped and self.num_forced_tokens < len(self.latent_suffix):
            self.append_token(self.latent_suffix[self.num_forced_tokens])
            self.num_forced_tokens += 1
            return False
        self.append_token(token_id)
        return True

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table,
                self.group_id, self.stream_idx, self.decode_step, self.latent_steps, self.latent_until,
                self.num_latent_tokens, self.latent_stopped, self.latent_suffix, self.num_forced_tokens, last_state)

    def __setstate__(self, state):
        (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table,
         self.group_id, self.stream_idx, self.decode_step, self.latent_steps, self.latent_until,
         self.num_latent_tokens, self.latent_stopped, self.latent_suffix, self.num_forced_tokens, last_state) = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state


class SequenceGroup:
    """The N streams of one problem: admitted, preempted and freed as a unit, decoded in lockstep."""
    counter = count()

    def __init__(self, seqs: list[Sequence]):
        self.group_id = next(SequenceGroup.counter)
        self.seqs = seqs
        for stream_idx, seq in enumerate(seqs):
            seq.group, seq.group_id, seq.stream_idx = self, self.group_id, stream_idx

    def __len__(self):
        return len(self.seqs)

    @property
    def is_finished(self):
        return all(seq.is_finished for seq in self.seqs)

    @property
    def unfinished_seqs(self):
        return [seq for seq in self.seqs if not seq.is_finished]
