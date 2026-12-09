import torch.distributed as dist


# With one GPU there is no process group (NCCL does not exist on Windows): rank 0 of 1.
def get_tp_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_tp_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1
