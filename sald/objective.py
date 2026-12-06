"""The SALD training objective (paper Algorithm 1, Eqs. 15-16) and the uniform SFT baseline (Base SFT).

    L_SALD = (1/B) sum_i omega_i * l_i^SAD,     l_i^SAD = w(t_h,i)/D * sum_p M_i,p r_h,i,p^2
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .agd import advantage, agd_weight
from .sad import sad_weight
from .tam import TemporalAdvantageMemory, base_gap


@dataclass
class SALDConfig:
    tau: float = 0.5               # AGD temperature (Eq. 5)
    tau_s: float = 0.5             # SAD temperature (Eq. 13)
    tam_alpha: float = 0.9         # TAM EMA decay (Eq. 10)
    tam_lambda: float = 0.5        # TAM modulation strength (Eq. 9)
    delta_max: int = 250           # largest easy-hard gap, in schedule steps
    ramp_steps: int | None = None  # K in Eq. (8); None -> half of the training steps


def sample_unit(n: int, density: str, device, logit_mean: float = 0.0, logit_std: float = 1.0) -> torch.Tensor:
    """u in (0, 1) per sample. logit_normal is the LogitNormal of Algorithm 1."""
    if density == "logit_normal":
        return torch.sigmoid(torch.randn(n, device=device) * logit_std + logit_mean)
    if density == "uniform":
        return torch.rand(n, device=device)
    raise ValueError(f"unknown timestep density '{density}'")


def levels(u: torch.Tensor, gaps: torch.Tensor, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    """k_e = floor(u (T - delta)), k_h = k_e + delta  (Algorithm 1, line 8). Both lie in [0, T)."""
    gaps = gaps.to(u.device)
    k_e = torch.floor(u * (T - gaps).float()).long()
    k_e = torch.minimum(k_e, T - 1 - gaps)  # guards u == 1.0 in float32
    return k_e, k_e + gaps


def per_sample_mse(r: torch.Tensor, w: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """w(t)/D * sum_p (M_p) r_p^2 -> [B]."""
    sq = r.float().square()
    if mask is not None:
        sq = mask * sq
    return w * sq.flatten(1).mean(dim=1)


def sft_loss(adapter, model, x0, cond, density: str, density_kw: dict):
    """Uniform flow-matching / DDPM loss on one path, with the same timestep density."""
    T = adapter.num_levels
    u = sample_unit(x0.shape[0], density, x0.device, **density_kw)
    k = torch.clamp(torch.floor(u * T).long(), max=T - 1)
    eps = torch.randn_like(x0)
    r = adapter.predict(model, adapter.add_noise(x0, eps, k), k, cond).float() - adapter.target(x0, eps, k).float()
    loss_i = per_sample_mse(r, adapter.loss_weight(k))
    return loss_i.mean(), {"loss_h": loss_i.mean().item(), "t_mean": k.float().mean().item() / T}


def sald_loss(adapter, model, x0, cond, image_ids, step: int, cfg: SALDConfig, total_steps: int,
              tam: TemporalAdvantageMemory, gap_generator: torch.Generator, density: str, density_kw: dict):
    """One SALD step (Algorithm 1). Returns (loss for backward on this rank, scalar logs).

    The returned loss is this rank's mean over its b samples; with omega normalized over the global
    batch B = b * world_size and DDP gradient averaging, the update equals the gradient of Eq. (16).
    """
    B, T = x0.shape[0], adapter.num_levels
    if cfg.delta_max >= T:
        raise ValueError(f"delta_max ({cfg.delta_max}) must be < T ({T})")
    K = cfg.ramp_steps if cfg.ramp_steps is not None else max(total_steps // 2, 2)

    # gaps: curriculum (Eq. 8) modulated by the TAM memory (Eq. 9)
    d_base = base_gap(step, cfg.delta_max, K, gap_generator)
    gaps = tam.gaps(image_ids, d_base, cfg.delta_max)

    # easy and hard levels of the same pair, independent noises
    u = sample_unit(B, density, x0.device, **density_kw)
    k_e, k_h = levels(u, gaps, T)
    eps_e, eps_h = torch.randn_like(x0), torch.randn_like(x0)
    with torch.no_grad():  # easy path: internal reference, no gradient
        pred_e = adapter.predict(model, adapter.add_noise(x0, eps_e, k_e), k_e, cond)
    pred_h = adapter.predict(model, adapter.add_noise(x0, eps_h, k_h), k_h, cond)  # hard path: gradient

    r_e = pred_e.float() - adapter.target(x0, eps_e, k_e).float()
    r_h = pred_h.float() - adapter.target(x0, eps_h, k_h).float()
    w_h = adapter.loss_weight(k_h)
    loss_e = per_sample_mse(r_e, adapter.loss_weight(k_e))
    loss_h = per_sample_mse(r_h, w_h)

    # SAD: frequency-derived latent weight (Eqs. 11-14), not detached; SAD-weighted hard loss (Eq. 15)
    mask = sad_weight(r_e, r_h, cfg.tau_s)
    loss_sad = per_sample_mse(r_h, w_h, mask)

    # AGD: advantage and normalized differentiable weight (Eqs. 4-5)
    adv = advantage(loss_h, loss_e)
    omega = agd_weight(adv, cfg.tau)

    # TAM: store the numerical advantage for the next visit of each image (Eq. 10)
    tam.update(image_ids, adv.detach())

    loss = (omega * loss_sad).mean()  # Eq. (16), this rank's share

    logs = {
        "loss_e": loss_e.mean().item(), "loss_h": loss_h.mean().item(), "loss_sad": loss_sad.mean().item(),
        "adv": adv.mean().item(), "omega_min": omega.min().item(), "omega_max": omega.max().item(),
        "delta_base": d_base, "delta_mean": gaps.float().mean().item(),
        "t_e": k_e.float().mean().item() / T, "t_h": k_h.float().mean().item() / T,
    }
    return loss, logs
