"""Run configuration: dataclass defaults < YAML file(s) < command-line flags.

    python -m sald.train --config configs/sana_0.6b_512.yaml --data_dir data/flickr1k --tau 0.1
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field, fields

import yaml

from .objective import SALDConfig


@dataclass
class TrainConfig:
    # model
    preset: str = "sana_0.6b_512"       # key of sald.models.PRESETS
    model_path: str | None = None       # override the preset checkpoint
    transformer_dtype: str = "fp32"     # master weights; compute runs under bf16 autocast
    frozen_dtype: str = "bf16"          # text encoder / VAE (PixArt and FLUX VAEs always fp32)
    text_like_inference: bool = True    # encode captions exactly as the pipeline does at inference
    gradient_checkpointing: bool = False
    # method
    method: str = "sald"                # sald | sft
    density: str | None = None          # timestep density; None -> backbone default (flow: logit_normal, ddpm: uniform)
    logit_mean: float = 0.0
    logit_std: float = 1.0
    # data
    data_dir: str = ""
    caption_file: str = "caption_train.json"
    images_dir: str = "images"
    resolution: int | None = None       # None -> preset resolution
    max_captions_per_image: int = 5
    random_flip: bool = True
    num_workers: int = 4
    # optimization (paper App. "Training and Evaluation Configuration")
    max_train_steps: int = 10000
    global_batch_size: int = 8          # B; AGD normalizes over exactly this many samples
    learning_rate: float | None = None  # None -> preset LR (Table 1)
    lr_scheduler: str = "constant_with_warmup"
    lr_warmup_steps: int = 500
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_weight_decay: float = 1e-2
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    mixed_precision: str = "bf16"
    allow_tf32: bool = True
    seed: int = 42
    # output
    output_dir: str = "results/debug"
    log_every: int = 10
    checkpoint_every: int = 2000
    checkpoints_total_limit: int = 2
    resume: str | None = None           # "latest" or a checkpoint directory
    validation_every: int = 0           # 0 disables periodic sample grids
    validation_prompts: list[str] = field(default_factory=lambda: [
        "a small bird with a red head and black wings perched on a branch",
        "a bowl of fresh fruit on a wooden table",
        "a city street at night with glowing neon signs",
        "a mountain lake at sunrise with mist over the water",
    ])
    save_pipeline: bool = True          # save a full diffusers pipeline at the end
    sald: SALDConfig = field(default_factory=SALDConfig)


def _bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if v.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got '{v}'")


def _caster(f: dataclasses.Field):
    t = str(f.type)
    if "bool" in t:
        return _bool
    if "int" in t and "float" not in t:
        return lambda v: None if v.lower() == "none" else int(v)
    if "float" in t:
        return lambda v: None if v.lower() == "none" else float(v)
    return lambda v: None if v.lower() == "none" else v


def _apply(cfg: TrainConfig, flat: dict) -> None:
    sald_names = {f.name for f in fields(SALDConfig)}
    for k, v in flat.items():
        if k == "sald" and isinstance(v, dict):
            _apply(cfg, v)
        elif k in sald_names:
            setattr(cfg.sald, k, v)
        elif hasattr(cfg, k):
            setattr(cfg, k, v)
        else:
            raise KeyError(f"unknown config key '{k}'")


def parse_config(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser(description="SALD / Base SFT fine-tuning")
    p.add_argument("--config", action="append", default=[], help="YAML file(s), applied in order")
    for f in fields(TrainConfig):
        if f.name in ("sald", "validation_prompts"):
            continue
        p.add_argument(f"--{f.name}", type=_caster(f), default=argparse.SUPPRESS)
    for f in fields(SALDConfig):
        p.add_argument(f"--{f.name}", type=_caster(f), default=argparse.SUPPRESS)
    args = vars(p.parse_args(argv))
    cfg = TrainConfig()
    for path in args.pop("config"):
        with open(path) as fh:
            _apply(cfg, yaml.safe_load(fh) or {})
    _apply(cfg, args)
    return cfg


def to_dict(cfg: TrainConfig) -> dict:
    return dataclasses.asdict(cfg)
