import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, LATENT_TOKEN
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.layers.latent import latent_embed, latent_store
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        if self.world_size > 1:    # one GPU needs no process group (and NCCL does not exist on Windows)
            dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.init_latent_realign()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def init_latent_realign(self):
        """A latent step's input is the post-norm hidden state h of the previous position, realigned as in
        LatentMAS: e = h, or e = h @ W with "matrix", then rescaled to the mean row norm of the input embedding E.
        W = solve(U^T U + 1e-5 I, U^T E) in fp32, with U the lm_head weight."""
        E = self.model.model.embed_tokens.weight.float()
        self.latent_target_norm = E.norm(dim=1).mean().item()
        self.latent_W = None
        if self.config.latent_realign == "matrix":
            U = self.model.lm_head.weight.float()
            I = torch.eye(E.size(1), dtype=torch.float32)
            self.latent_W = torch.linalg.solve(U.T @ U + 1e-5 * I, U.T @ E)

    def store_latent(self, hidden_states: torch.Tensor, latent_out: torch.Tensor):
        """Realigns each row's hidden state into latent_buf[latent_out[row]] (rows with -1 store nothing)."""
        x = hidden_states if self.latent_W is None else hidden_states.float() @ self.latent_W
        latent_store(x, latent_out, self.latent_buf, self.latent_target_norm)

    def forward_decode(self, input_ids: torch.Tensor, positions: torch.Tensor, latent_in: torch.Tensor,
                       latent_out: torch.Tensor) -> torch.Tensor:
        """One decode step, as captured in the CUDA graphs: each row's input is its token's embedding or, for a
        latent step, its stored latent input; rows in latent mode then store their next latent input."""
        if self.world_size > 1:    # latent steps need tensor_parallel_size 1
            return self.model(input_ids, positions)
        inputs_embeds = latent_embed(input_ids, latent_in, self.model.model.embed_tokens.weight, self.latent_buf)
        hidden_states = self.model(None, positions, inputs_embeds)
        self.store_latent(hidden_states, latent_out)
        return hidden_states

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        # The next latent input of a sequence is stored at the row of the KV block holding the position that
        # produced it. Only that sequence writes KV there while it lives, so rows never collide and need no freeing.
        self.latent_buf = torch.zeros(config.num_kvcache_blocks, hf_config.hidden_size)

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        latent_out = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            latent_out.append(seq.block_table[(end - 1) // self.block_size] if seq.in_latent_mode and seq.block_table else -1)
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        if max(latent_out) >= 0:
            latent_out = torch.tensor(latent_out, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        else:    # no sequence in latent mode (also the warmup, which runs before latent_buf exists)
            latent_out = None
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions, None, latent_out

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        latent_in = []     # latent_buf row of a latent step's input: the block of the previous position
        latent_out = []    # latent_buf row for a row in latent mode: the block of this position
        for seq in seqs:
            n = len(seq)
            input_ids.append(max(seq.last_token, 0))    # a latent row reads latent_buf; never a token id of -1
            positions.append(n - 1)
            context_lens.append(n)
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
            latent_in.append(seq.block_table[(n - 2) // self.block_size] if seq.last_token == LATENT_TOKEN else -1)
            latent_out.append(seq.block_table[(n - 1) // self.block_size] if seq.in_latent_mode else -1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        latent_in = torch.tensor(latent_in, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        latent_out = torch.tensor(latent_out, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions, latent_in, latent_out

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        if all(seq.top_k <= 0 and seq.top_p >= 1.0 for seq in seqs):
            return temperatures, None, None
        top_ks = torch.tensor([seq.top_k for seq in seqs], dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        top_ps = torch.tensor([seq.top_p for seq in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures, top_ks, top_ps

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool,
                  latent_in: torch.Tensor | None, latent_out: torch.Tensor | None) -> torch.Tensor:
        """Returns the post-norm hidden state of the last position of each sequence."""
        if is_prefill:
            hidden_states = self.model(input_ids, positions)[get_context().cu_seqlens_q[1:] - 1]
            if latent_out is not None:
                self.store_latent(hidden_states, latent_out)
            return hidden_states
        if self.enforce_eager or input_ids.size(0) > 512:
            return self.forward_decode(input_ids, positions, latent_in, latent_out)
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["latent_in"].fill_(-1)
            graph_vars["latent_in"][:bs] = latent_in
            graph_vars["latent_out"].fill_(-1)
            graph_vars["latent_out"][:bs] = latent_out
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return graph_vars["outputs"][:bs]

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions, latent_in, latent_out = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        hidden_states = self.run_model(input_ids, positions, is_prefill, latent_in, latent_out)
        reset_context()    # so compute_logits takes hidden_states as they are: one row per sequence
        # Rows in latent mode have stored their next input; they need logits only to look for latent_until. Rows whose
        # next input is a forced latent_suffix token need none either.
        sampled = [i for i, seq in enumerate(seqs) if seq.needs_logits]
        if not sampled:    # all latent steps or forced tokens: no lm_head, no sampler, no host sync
            return [LATENT_TOKEN] * len(seqs) if self.rank == 0 else None
        if len(sampled) < len(seqs):
            hidden_states = hidden_states[torch.tensor(sampled, pin_memory=True).cuda(non_blocking=True)]
        logits = self.model.compute_logits(hidden_states)
        if self.rank != 0:
            return None
        sampled_ids = self.sampler(logits, *self.prepare_sample([seqs[i] for i in sampled])).tolist()
        if len(sampled) == len(seqs):
            return sampled_ids
        token_ids = [LATENT_TOKEN] * len(seqs)
        for i, token_id in zip(sampled, sampled_ids):
            token_ids[i] = token_id
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        latent_in = torch.full((max_bs,), -1, dtype=torch.int64)
        latent_out = torch.full((max_bs,), -1, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            args = input_ids[:bs], positions[:bs], latent_in[:bs], latent_out[:bs]
            outputs[:bs] = self.forward_decode(*args)    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.forward_decode(*args)    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            latent_in=latent_in,
            latent_out=latent_out,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
