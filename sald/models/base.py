"""Model adapters: everything SALD needs from a backbone, behind one small interface.

Noise levels are indexed by an integer k in [0, T) on a discretized schedule that INCREASES with k
(paper: sigma_0 < ... < sigma_{T-1}); the easy level is k_e and the hard level k_e + delta.

  flow  (SANA, FLUX.2):  z = (1 - s_k) x0 + s_k eps,                target u = eps - x0   (Eq. 1)
  ddpm  (PixArt-Sigma):  z = sqrt(ab_k) x0 + sqrt(1 - ab_k) eps,    target eps            (App. B)

All residuals are returned as [B, C, H, W] so that SAD can take a 2D FFT over the latent grid.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class Adapter(ABC):
    kind: str  # "flow" or "ddpm"
    default_density: str  # timestep density used by the backbone's own training recipe
    num_levels: int  # T

    transformer: torch.nn.Module  # the only trainable module

    @abstractmethod
    def to_device(self, device: torch.device) -> None: ...

    @abstractmethod
    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[-1, 1] images [B, 3, H, W] -> clean latents x0 [B, C, h, w] (float32)."""

    @abstractmethod
    @torch.no_grad()
    def encode_text(self, captions: list[str]) -> dict[str, Any]:
        """Captions -> conditioning dict accepted by `predict`."""

    @abstractmethod
    def predict(self, model: torch.nn.Module, z: torch.Tensor, k: torch.Tensor, cond: dict) -> torch.Tensor:
        """Network output for noisy latents z [B, C, h, w] at level indices k [B]; returns [B, C, h, w]."""

    @abstractmethod
    def add_noise(self, x0: torch.Tensor, eps: torch.Tensor, k: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def target(self, x0: torch.Tensor, eps: torch.Tensor, k: torch.Tensor) -> torch.Tensor: ...

    def loss_weight(self, k: torch.Tensor) -> torch.Tensor:
        """w(t) of Eq. (3), per sample. Default: uniform (w = 1), as in SANA/FLUX/PixArt fine-tuning."""
        return torch.ones(k.shape[0], dtype=torch.float32, device=k.device)

    @abstractmethod
    def pipeline(self, transformer: torch.nn.Module):
        """A diffusers pipeline for sampling with the given (unwrapped) transformer."""

    sample_kwargs: dict = {}  # default inference settings (paper Table 1)


class FlowAdapter(Adapter):
    """Rectified-flow backbones. `sigmas` is the ascending training grid taken from the scheduler."""

    kind = "flow"
    default_density = "logit_normal"

    def _set_grid(self, scheduler) -> None:
        # FlowMatchEulerDiscreteScheduler stores its training sigmas in DESCENDING order (with the
        # static shift applied when use_dynamic_shifting=False). Flip to ascending noise.
        sig = scheduler.sigmas
        sig = sig[:-1] if sig.numel() == scheduler.config.num_train_timesteps + 1 else sig
        self.sigmas = sig.flip(0).float().clone()
        self.num_levels = self.sigmas.numel()
        if not torch.all(self.sigmas[1:] > self.sigmas[:-1]):
            raise ValueError("flow sigma grid is not strictly increasing")

    def sigma(self, k: torch.Tensor) -> torch.Tensor:
        return self.sigmas.to(k.device)[k]

    def add_noise(self, x0, eps, k):
        s = self.sigma(k).view(-1, 1, 1, 1)
        return (1.0 - s) * x0 + s * eps

    def target(self, x0, eps, k):
        return eps - x0


class DDPMAdapter(Adapter):
    """epsilon- (or v-) prediction DDPM backbones (paper Appendix B)."""

    kind = "ddpm"
    default_density = "uniform"

    def _set_schedule(self, scheduler) -> None:
        self.alphas_cumprod = scheduler.alphas_cumprod.float().clone()
        self.num_levels = self.alphas_cumprod.numel()
        self.prediction_type = scheduler.config.prediction_type
        if self.prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError(f"unsupported prediction_type {self.prediction_type}")

    def _ab(self, k):
        return self.alphas_cumprod.to(k.device)[k].view(-1, 1, 1, 1)

    def add_noise(self, x0, eps, k):
        ab = self._ab(k)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps

    def target(self, x0, eps, k):
        if self.prediction_type == "epsilon":
            return eps
        ab = self._ab(k)
        return ab.sqrt() * eps - (1.0 - ab).sqrt() * x0
