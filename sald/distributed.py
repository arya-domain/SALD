"""Small torch.distributed helpers. All functions are no-ops in a single process."""

from __future__ import annotations

import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


def gather_cat(x: torch.Tensor) -> torch.Tensor:
    """Concatenate a [b, ...] tensor from every rank along dim 0 (no autograd)."""
    if not is_dist():
        return x
    x = x.contiguous()
    sizes = [torch.zeros(1, dtype=torch.long, device=x.device) for _ in range(world_size())]
    dist.all_gather(sizes, torch.tensor([x.shape[0]], device=x.device))
    if len({int(s) for s in sizes}) != 1:
        raise RuntimeError("gather_cat needs equal per-rank batch sizes (use drop_last=True)")
    out = [torch.empty_like(x) for _ in range(world_size())]
    dist.all_gather(out, x)
    return torch.cat(out, dim=0)


def gather_cat_autograd(x: torch.Tensor) -> torch.Tensor:
    """Like gather_cat, but gradients flow back to the rank that produced each slice.

    torch.distributed.nn.functional.all_gather's backward sums the incoming gradients of every
    rank for each slice, which is what the globally coupled AGD normalization needs.
    """
    if not is_dist():
        return x
    from torch.distributed.nn.functional import all_gather

    return torch.cat(all_gather(x.contiguous()), dim=0)
