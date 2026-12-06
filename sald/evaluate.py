"""FID / CLIP score / LPIPS evaluation (paper Sec. 4 "Evaluation Protocol").

    accelerate launch --num_processes 8 -m sald.evaluate --run_dir results/x --data_dir DATA
    accelerate launch --num_processes 8 -m sald.evaluate --preset sana_0.6b_512 --data_dir DATA   # base model

One image is generated per (image, caption) validation pair, with seed = base seed + pair index.
  FID   : torchmetrics FrechetInceptionDistance, 2048-d pool features, real = the pair's ground-truth image
  CLIP  : 100 * cos(image, caption), OpenAI CLIP ViT-L/14
  LPIPS : VGG LPIPS between each generated image and its ground-truth image
Sampling defaults come from paper Table 1 (20 steps / guidance 5; FLUX.2 klein 50 / 4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import ImageCaptionDataset
from .models import PRESETS, build_adapter


def load_transformer(adapter, run_dir: Path):
    cls = type(adapter.transformer)
    return cls.from_pretrained(run_dir / "transformer", torch_dtype=torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=None, help="training output dir (uses its config.json and transformer/)")
    ap.add_argument("--preset", default=None, help="evaluate the pretrained preset instead of a run")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--caption_file", default="caption_val.json")
    ap.add_argument("--images_dir", default="images")
    ap.add_argument("--max_captions_per_image", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N pairs")
    ap.add_argument("--num_inference_steps", type=int, default=None)
    ap.add_argument("--guidance_scale", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_images", action="store_true")
    ap.add_argument("--out", default=None, help="metrics JSON path (default: <run_dir>/eval_<steps>steps.json)")
    a = ap.parse_args()

    from accelerate import PartialState
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    state = PartialState()
    dev = state.device

    if a.run_dir:
        cfg = json.loads((Path(a.run_dir) / "config.json").read_text())
        preset = cfg["preset"]
        family, _, extra, _, _ = PRESETS[preset]
        ckpt, res = cfg["resolved"]["checkpoint"], cfg["resolved"]["resolution"]
        text_like = cfg.get("text_like_inference", True)
    else:
        preset = a.preset
        family, ckpt, extra, res, _ = PRESETS[preset]
        text_like = True
    adapter = build_adapter(family, ckpt, "bf16", "bf16", text_like, **extra)
    adapter.to_device(dev)
    transformer = load_transformer(adapter, Path(a.run_dir)) if a.run_dir else adapter.transformer
    pipe = adapter.pipeline(transformer.to(dev, torch.bfloat16).eval())
    pipe.set_progress_bar_config(disable=True)
    kw = dict(adapter.sample_kwargs)
    if a.num_inference_steps:
        kw["num_inference_steps"] = a.num_inference_steps
    if a.guidance_scale is not None:
        kw["guidance_scale"] = a.guidance_scale

    ds = ImageCaptionDataset(a.data_dir, a.caption_file, a.images_dir, res, a.max_captions_per_image,
                             random_flip=False)
    n = min(len(ds), a.limit) if a.limit else len(ds)
    mine = list(range(state.process_index, n, state.num_processes))

    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(dev)
    import open_clip
    clip_model, _, clip_pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    clip_model, clip_tok = clip_model.to(dev).eval(), open_clip.get_tokenizer("ViT-L-14")
    from torchvision.transforms.functional import to_pil_image, to_tensor

    out_img = Path(a.run_dir or f"eval_{preset}") / "eval_images"
    clip_sum = torch.zeros(1, device=dev, dtype=torch.float64)
    lpips_sum = torch.zeros(1, device=dev, dtype=torch.float64)
    count = torch.zeros(1, device=dev, dtype=torch.float64)

    for s in range(0, len(mine), a.batch_size):
        idx = mine[s:s + a.batch_size]
        items = [ds[i] for i in idx]
        caps = [it["caption"] for it in items]
        real = torch.stack([it["pixel_values"] for it in items]).to(dev).add(1).div(2).clamp(0, 1)
        gens = [torch.Generator(device=dev).manual_seed(a.seed + i) for i in idx]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ims = pipe(prompt=caps, height=res, width=res, generator=gens, **kw).images
        fake = torch.stack([to_tensor(im) for im in ims]).to(dev)
        if fake.shape[-1] != res:
            fake = F.interpolate(fake, size=(res, res), mode="bilinear", antialias=True)
        with torch.no_grad():
            fid.update(real, real=True)
            fid.update(fake, real=False)
            lpips_sum += lpips(fake, real).double() * len(idx)
            ci = torch.stack([clip_pre(to_pil_image(x.cpu())) for x in fake]).to(dev)
            fi = F.normalize(clip_model.encode_image(ci).float(), dim=-1)
            ft = F.normalize(clip_model.encode_text(clip_tok(caps).to(dev)).float(), dim=-1)
            clip_sum += (100.0 * (fi * ft).sum(-1)).double().sum()
        count += len(idx)
        if a.save_images:
            out_img.mkdir(parents=True, exist_ok=True)
            for i, im in zip(idx, ims):
                im.save(out_img / f"{i:06d}.png")
        if state.is_main_process:
            print(f"{int(count.item()) * state.num_processes}/{n}", flush=True)

    # FID states are synced by torchmetrics in compute(); reduce the running sums manually.
    if state.num_processes > 1:
        import torch.distributed as dist
        for t in (clip_sum, lpips_sum, count):
            dist.all_reduce(t)
    fid_val = fid.compute().item()
    res_d = {"preset": preset, "run_dir": a.run_dir, "pairs": int(count.item()), **kw,
             "FID": fid_val, "CLIP": (clip_sum / count).item(), "LPIPS": (lpips_sum / count).item()}
    if state.is_main_process:
        out = Path(a.out) if a.out else Path(a.run_dir or ".") / f"eval_{kw['num_inference_steps']}steps.json"
        out.write_text(json.dumps(res_d, indent=2))
        print(json.dumps(res_d, indent=2))


if __name__ == "__main__":
    main()
