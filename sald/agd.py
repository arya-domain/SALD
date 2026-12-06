"""Advantage-Guided Diffusion (AGD), paper Sec. 3.2, Eqs. (4)-(6).

    A_i     = l_h,i - sg(l_e,i)                     (only the easy reference is stopped)
    q_i     = sigmoid(A_i / tau)
    omega_i = B q_i / sum_j q_j                     (sum over the GLOBAL batch; mean(omega) = 1)

omega is NOT detached: the gradient includes the path through q_i and the coupling through the
normalizer (Appendix "Gradient through the AGD weight", Eq. agd-gradient).
"""

from __future__ import annotations

import torch

from .distributed import gather_cat_autograd


def advantage(loss_hard: torch.Tensor, loss_easy: torch.Tensor) -> torch.Tensor:
    """A_i = l_h - sg(l_e) (Eq. 4); grad A = grad l_h."""
    return loss_hard - loss_easy.detach()


def agd_weight(adv_local: torch.Tensor, tau: float) -> torch.Tensor:
    """omega for this rank's slice of the global batch (Eq. 5).

    The normalizer sum_j q_j runs over all ranks (global batch B = b * world_size), with autograd
    across ranks, so omega_i = B q_i / Z exactly as in a single process holding the whole batch.
    """
    q_local = torch.sigmoid(adv_local.float() / tau)
    q_all = gather_cat_autograd(q_local)
    return q_all.numel() * q_local / q_all.sum()
