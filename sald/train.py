"""SALD / Base SFT fine-tuning entry point.

    accelerate launch --num_processes 8 -m sald.train --config configs/sana_0.6b_512.yaml --data_dir DATA \
        --output_dir results/x          (or simply: bash run.sh, see README)

`global_batch_size` is the paper's B (default 8): it is split evenly over processes and the AGD
weights are normalized over all B samples. There is no gradient accumulation, because AGD
normalization over accumulated micro-batches would no longer be Eq. (5).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import DataLoaderConfiguration, ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader

from .config import parse_config, to_dict
from .data import ImageCaptionDataset, collate
from .models import PRESETS, build_adapter
from .objective import sft_loss, sald_loss
from .tam import TemporalAdvantageMemory


def checkpoints(out: Path) -> list[Path]:
    return sorted((p for p in out.glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[1]))


@torch.no_grad()
def sample_grid(adapter, transformer, prompts, resolution, seed, path, device):
    from PIL import Image

    pipe = adapter.pipeline(transformer)
    pipe.set_progress_bar_config(disable=True)
    images = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(seed + i)
            images.append(pipe(prompt=prompt, height=resolution, width=resolution, generator=g,
                               **adapter.sample_kwargs).images[0])
    cols = min(4, len(images))
    rows = math.ceil(len(images) / cols)
    grid = Image.new("RGB", (cols * resolution, rows * resolution))
    for i, im in enumerate(images):
        grid.paste(im.resize((resolution, resolution)), ((i % cols) * resolution, (i // cols) * resolution))
    grid.save(path)


def main(argv=None):
    cfg = parse_config(argv)
    family, ckpt, extra, preset_res, preset_lr = PRESETS[cfg.preset]
    resolution = cfg.resolution or preset_res
    lr = cfg.learning_rate if cfg.learning_rate is not None else preset_lr
    out = Path(cfg.output_dir)

    accelerator = Accelerator(
        mixed_precision=cfg.mixed_precision,
        project_config=ProjectConfiguration(project_dir=str(out)),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True),  # resumable order
    )
    W = accelerator.num_processes
    if cfg.global_batch_size % W:
        raise ValueError(f"global_batch_size {cfg.global_batch_size} is not divisible by {W} processes")
    per_device = cfg.global_batch_size // W
    set_seed(cfg.seed, device_specific=True)  # different noise per rank
    if cfg.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    is_main = accelerator.is_main_process
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(to_dict(cfg) | {"resolved": {
            "family": family, "checkpoint": cfg.model_path or ckpt, "resolution": resolution,
            "learning_rate": lr, "num_processes": W, "per_device_batch": per_device}}, indent=2))

    def log(msg):
        if is_main:
            print(msg, flush=True)

    # ---- model ----------------------------------------------------------------------------------
    adapter = build_adapter(family, cfg.model_path or ckpt, cfg.transformer_dtype, cfg.frozen_dtype,
                            cfg.text_like_inference, **extra)
    adapter.to_device(accelerator.device)
    transformer = adapter.transformer
    transformer.requires_grad_(True).train()
    if cfg.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    density = cfg.density or adapter.default_density
    density_kw = {"logit_mean": cfg.logit_mean, "logit_std": cfg.logit_std} if density == "logit_normal" else {}

    # ---- data -----------------------------------------------------------------------------------
    ds = ImageCaptionDataset(cfg.data_dir, cfg.caption_file, cfg.images_dir, resolution,
                             cfg.max_captions_per_image, cfg.random_flip)
    if len(ds) < cfg.global_batch_size:
        raise ValueError("dataset smaller than one global batch")
    loader = DataLoader(ds, batch_size=per_device, shuffle=True, drop_last=True, collate_fn=collate,
                        num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0)
    if cfg.method not in ("sald", "sft"):
        raise ValueError(f"method must be 'sald' or 'sft', got '{cfg.method}'")

    tam = None
    if cfg.method == "sald":
        tam = TemporalAdvantageMemory(ds.num_images, cfg.sald.tam_alpha, cfg.sald.tam_lambda)
        accelerator.register_for_checkpointing(tam)

    # ---- optimization ---------------------------------------------------------------------------
    params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(cfg.adam_beta1, cfg.adam_beta2),
                                  weight_decay=cfg.adam_weight_decay, eps=cfg.adam_epsilon)
    # accelerate steps prepared schedulers once per process; scale so warmup counts optimizer steps.
    lr_sched = get_scheduler(cfg.lr_scheduler, optimizer, num_warmup_steps=cfg.lr_warmup_steps * W,
                             num_training_steps=cfg.max_train_steps * W)
    model, optimizer, loader, lr_sched = accelerator.prepare(transformer, optimizer, loader, lr_sched)

    step, skip = 0, 0
    if cfg.resume:
        ck = checkpoints(out)[-1] if cfg.resume == "latest" and checkpoints(out) else (
            Path(cfg.resume) if cfg.resume != "latest" else None)
        if ck is None:
            log("resume=latest but no checkpoint found; starting from scratch")
        else:
            accelerator.load_state(str(ck))
            step = int(ck.name.split("-")[1])
            skip = step % len(loader)
            log(f"resumed from {ck} at step {step}")

    log(f"preset={cfg.preset} family={family} method={cfg.method} res={resolution} lr={lr} "
        f"B={cfg.global_batch_size} ({W}x{per_device}) density={density} T={adapter.num_levels}")
    log(f"dataset: {len(ds)} pairs / {ds.num_images} images; SALD={to_dict(cfg)['sald']}")

    logf = open(out / "train_log.jsonl", "a") if is_main else None
    t0 = time.time()
    epoch = step // len(loader)
    while step < cfg.max_train_steps:
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        it = accelerator.skip_first_batches(loader, skip) if skip else loader
        skip = 0
        for batch in it:
            x0 = adapter.encode_images(batch["pixel_values"])
            cond = adapter.encode_text(batch["caption"])
            if cfg.method == "sft":
                loss, logs = sft_loss(adapter, model, x0, cond, density, density_kw)
            else:
                gap_gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + step)  # same on every rank
                loss, logs = sald_loss(adapter, model, x0, cond, batch["image_id"], step, cfg.sald,
                                       cfg.max_train_steps, tam, gap_gen, density, density_kw)
            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            lr_sched.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.log_every == 0 or step == 1:
                gl = accelerator.reduce(loss.detach(), reduction="mean").item()
                rec = {"step": step, "loss": gl, "lr": lr_sched.get_last_lr()[0],
                       "grad_norm": float(grad_norm), "sec_per_step": (time.time() - t0) / cfg.log_every} | logs
                if tam is not None:
                    rec |= tam.stats()
                t0 = time.time()
                if is_main:
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                    log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))

            if step % cfg.checkpoint_every == 0 or step == cfg.max_train_steps:
                accelerator.save_state(str(out / f"checkpoint-{step}"))
                if is_main:
                    for old in checkpoints(out)[:-cfg.checkpoints_total_limit]:
                        shutil.rmtree(old)

            if cfg.validation_every and step % cfg.validation_every == 0 and is_main:
                (out / "samples").mkdir(exist_ok=True)
                model.eval()
                sample_grid(adapter, accelerator.unwrap_model(model), cfg.validation_prompts, resolution,
                            cfg.seed, out / "samples" / f"step_{step:07d}.png", accelerator.device)
                model.train()
            if cfg.validation_every:
                accelerator.wait_for_everyone()

            if step >= cfg.max_train_steps:
                break
        epoch += 1

    accelerator.wait_for_everyone()
    if is_main:
        final = accelerator.unwrap_model(model)
        final.save_pretrained(out / "transformer")
        if tam is not None:
            torch.save(tam.state_dict(), out / "tam_final.pt")
        if cfg.save_pipeline:
            adapter.pipeline(final).save_pretrained(out / "pipeline")
        if cfg.validation_every:
            (out / "samples").mkdir(exist_ok=True)
            sample_grid(adapter, final.eval(), cfg.validation_prompts, resolution, cfg.seed,
                        out / "samples" / "final.png", accelerator.device)
        log(f"done: {out}")
        logf.close()
    accelerator.end_training()


if __name__ == "__main__":
    main()
