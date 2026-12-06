"""Backbone registry. Presets follow paper Table 1 (checkpoint, resolution, learning rate).

Checkpoints are pinned to the Hub revisions used for this release. If `env_preparation.sh` downloaded a
repository into `<repo>/models/<name>` (or $SALD_MODELS_DIR/<name>), that local copy is used instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

# Hub repository -> pinned revision
REVISIONS = {
    "Efficient-Large-Model/Sana_600M_512px_diffusers": "83d7a190bfd1fd070570a793d2dab5c7a3231b9d",
    "Efficient-Large-Model/Sana_1600M_512px_diffusers": "3cd2e03a6210b8acc4390e8ffcd76e6e3b899e57",
    "Efficient-Large-Model/Sana_600M_1024px_diffusers": "28f3af7689de15f3883d5863059a2fca0aa9b829",
    "Efficient-Large-Model/Sana_1600M_1024px_diffusers": "ac0da2ff55fbe434795be0dce883042e4d49e2fc",
    "PixArt-alpha/PixArt-Sigma-XL-2-512-MS": "76fb7eb5a9314bc1e4e479d2f13447517fca9be4",
    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS": "e102b3591cc82e97071b8b4cb90d834d0c487207",
    "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers": "2c17b4e85261cd549b4068d086b7c2ba9d468e9f",
    "black-forest-labs/FLUX.2-klein-base-4B": "a3b4f4849157f664bdbc776fd7453c2783562f4d",
}

PIXART_BASE = "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers"

PRESETS = {
    # name: (family, checkpoint, extra kwargs, resolution, learning rate)
    "sana_0.6b_512": ("sana", "Efficient-Large-Model/Sana_600M_512px_diffusers", {}, 512, 1e-4),
    "sana_1.6b_512": ("sana", "Efficient-Large-Model/Sana_1600M_512px_diffusers", {}, 512, 1e-4),
    "sana_0.6b_1024": ("sana", "Efficient-Large-Model/Sana_600M_1024px_diffusers", {}, 1024, 1e-4),
    "sana_1.6b_1024": ("sana", "Efficient-Large-Model/Sana_1600M_1024px_diffusers", {}, 1024, 1e-4),
    "pixart_sigma_512": ("pixart_sigma", "PixArt-alpha/PixArt-Sigma-XL-2-512-MS", {"base_path": PIXART_BASE}, 512, 2e-5),
    "pixart_sigma_1024": ("pixart_sigma", "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", {"base_path": PIXART_BASE}, 1024, 2e-5),
    "flux2_klein_base_4b": ("flux2_klein", "black-forest-labs/FLUX.2-klein-base-4B", {}, 1024, 1e-5),
}

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def models_dir() -> Path:
    return Path(os.environ.get("SALD_MODELS_DIR", Path(__file__).resolve().parents[2] / "models"))


def resolve(repo: str) -> tuple[str, str | None]:
    """(path, revision): the local copy under models/ if present, else the Hub id at its pinned revision."""
    local = models_dir() / repo.split("/")[-1]
    if (local / "model_index.json").exists() or (local / "transformer").is_dir():
        return str(local), None
    return repo, REVISIONS.get(repo)


def build_adapter(family: str, path: str, transformer_dtype: str = "fp32", frozen_dtype: str = "bf16",
                  text_like_inference: bool = True, **kw):
    td, fd = DTYPES[transformer_dtype], DTYPES[frozen_dtype]
    path, rev = resolve(path)
    if family == "sana":
        from .sana import SanaAdapter
        return SanaAdapter(path, td, fd, text_like_inference=text_like_inference, revision=rev)
    if family == "pixart_sigma":
        from .pixart_sigma import PixArtSigmaAdapter
        base, base_rev = resolve(kw["base_path"])
        return PixArtSigmaAdapter(path, base, td, fd, text_like_inference=text_like_inference,
                                  revision=rev, base_revision=base_rev)
    if family == "flux2_klein":
        from .flux2_klein import Flux2KleinAdapter
        return Flux2KleinAdapter(path, td, fd, revision=rev)
    raise ValueError(f"unknown model family '{family}'")
