"""Spectral Advantage Decomposition (SAD), paper Sec. 3.4, Eqs. (11)-(14).

    P_e = |F_r(r_e)|^2,  P_h = |F_r(r_h)|^2              (orthonormal 2D rFFT per channel)
    S   = P_h - sg(P_e)                                    (spectral advantage)
    G   = sigmoid(S / tau_s)                               (gate, per frequency bin)
    M~  = |F_r^{-1}(G)|                                    (zero-phase back-projection)
    M   = D * M~ / (sum_p M~_p + eps_m),  eps_m = 1e-8     (mean weight ~ 1)

Only the easy reference is stopped; M stays differentiable through P_h
(no stop-gradient in Eq. 14). Everything is computed in float32.
"""

from __future__ import annotations

import torch

EPS_M = 1e-8


def power_spectrum(residual: torch.Tensor) -> torch.Tensor:
    """|rFFT2(r)|^2 with orthonormal scaling. residual: [B, C, H, W] -> [B, C, H, W//2+1]."""
    f = torch.fft.rfft2(residual.float(), norm="ortho")
    return f.real.square() + f.imag.square()


def sad_gate(r_easy: torch.Tensor, r_hard: torch.Tensor, tau_s: float) -> torch.Tensor:
    """Spectral gate G = sigmoid((P_h - sg(P_e)) / tau_s) (Eqs. 12-13)."""
    s = power_spectrum(r_hard) - power_spectrum(r_easy.detach()).detach()
    return torch.sigmoid(s / tau_s)


def sad_weight(r_easy: torch.Tensor, r_hard: torch.Tensor, tau_s: float) -> torch.Tensor:
    """Frequency-derived latent weight M (Eqs. 13-14). Returns [B, C, H, W], float32, NOT detached."""
    if r_hard.ndim != 4:
        raise ValueError(f"SAD expects [B, C, H, W] residuals, got shape {tuple(r_hard.shape)}")
    H, W = r_hard.shape[-2:]
    gate = sad_gate(r_easy, r_hard, tau_s)
    m_tilde = torch.fft.irfft2(gate.to(torch.complex64), s=(H, W), norm="ortho").abs()
    d = m_tilde[0].numel()  # D = C*H*W
    return d * m_tilde / (m_tilde.sum(dim=(-3, -2, -1), keepdim=True) + EPS_M)
