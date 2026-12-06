"""Temporal Advantage Memory (TAM) and the noise-gap curriculum, paper Sec. 3.3, Eqs. (8)-(10).

    delta_base(s) = 1 + floor((Dmax - 1) s / (K - 1))      for 0 <= s < K
                  = d ~ Uniform{1, ..., Dmax}               for s >= K
    delta_i       = clip(round[delta_base (1 + lambda tanh(m_i))], 1, Dmax)
    m_i          <- alpha m_i + (1 - alpha) sg(A_i)

m holds ONE value per training IMAGE (all captions of an image share an entry; Appendix
"TAM Memory Usage"). It is a non-trainable buffer, identical on every rank: each update uses the
indices and advantages gathered from the whole global batch.
"""

from __future__ import annotations

import torch

from .distributed import gather_cat


def base_gap(step: int, delta_max: int, ramp_steps: int, generator: torch.Generator) -> int:
    """delta_base(s), Eq. (8). `generator` must be seeded identically on every rank."""
    if delta_max < 1:
        raise ValueError("delta_max must be >= 1")
    if step < ramp_steps:
        if ramp_steps <= 1:
            raise ValueError("ramp_steps (K) must be > 1")
        return 1 + ((delta_max - 1) * step) // (ramp_steps - 1)
    return int(torch.randint(1, delta_max + 1, (1,), generator=generator).item())


class TemporalAdvantageMemory:
    def __init__(self, num_images: int, alpha: float = 0.9, lam: float = 0.5):
        if not 0.0 < alpha < 1.0:
            raise ValueError("TAM alpha must be in (0, 1)")
        self.alpha = alpha
        self.lam = lam
        self.m = torch.zeros(num_images, dtype=torch.float32)
        self.visits = torch.zeros(num_images, dtype=torch.long)

    def gaps(self, image_ids: torch.Tensor, delta_base: int, delta_max: int) -> torch.Tensor:
        """delta_i for the given images (Eq. 9). Returns a long tensor on CPU."""
        m = self.m[image_ids.cpu()]
        d = torch.round(delta_base * (1.0 + self.lam * torch.tanh(m)))
        return d.clamp(1, delta_max).long()

    @torch.no_grad()
    def update(self, image_ids: torch.Tensor, adv: torch.Tensor) -> None:
        """Eq. (10) with the global batch. Call on every rank with its local ids/advantages.

        If an image appears more than once in the global batch (two of its captions), the updates
        are applied sequentially in global-batch order, as the per-pair loop in Algorithm 1 does.
        """
        ids = gather_cat(image_ids.to(adv.device)).cpu()
        a = gather_cat(adv.detach().float()).cpu()
        if torch.unique(ids).numel() == ids.numel():
            self.m[ids] = self.alpha * self.m[ids] + (1.0 - self.alpha) * a
        else:
            for i, v in zip(ids.tolist(), a.tolist()):
                self.m[i] = self.alpha * self.m[i] + (1.0 - self.alpha) * v
        self.visits.index_add_(0, ids, torch.ones_like(ids))

    def stats(self) -> dict:
        seen = self.visits > 0
        return {
            "tam_mean": self.m.mean().item(),
            "tam_std": self.m.std().item() if self.m.numel() > 1 else 0.0,
            "tam_min": self.m.min().item(),
            "tam_max": self.m.max().item(),
            "tam_updated_frac": seen.float().mean().item(),
            "tam_revisited_frac": (self.visits >= 2).float().mean().item(),
        }

    # accelerate.register_for_checkpointing API
    def state_dict(self) -> dict:
        return {"m": self.m, "visits": self.visits, "alpha": self.alpha, "lam": self.lam}

    def load_state_dict(self, sd: dict) -> None:
        if sd["m"].shape != self.m.shape:
            raise ValueError(f"TAM size mismatch: checkpoint {tuple(sd['m'].shape)} vs {tuple(self.m.shape)}")
        self.m = sd["m"].float().cpu()
        self.visits = sd["visits"].long().cpu()
        self.alpha, self.lam = sd["alpha"], sd["lam"]
