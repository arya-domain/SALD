"""FLUX.2 [klein] base (4B) flow-matching adapter.

Latents follow Flux2KleinPipeline exactly: VAE mode -> 2x2 patchify -> BatchNorm-statistics
normalization, giving x0 of shape [B, 4*C_vae, H/16, W/16]. The transformer sees those latents
packed as tokens; `predict` packs z and unpacks the output, so residuals (and SAD's FFT) live on the
[B, 128, h, w] latent grid. klein base is not guidance-distilled: guidance=None.
"""

from __future__ import annotations

import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from transformers import AutoTokenizer, Qwen3ForCausalLM

from .base import FlowAdapter

P = Flux2KleinPipeline  # static helpers (_patchify_latents, _pack_latents, ...)


class Flux2KleinAdapter(FlowAdapter):
    sample_kwargs = {"num_inference_steps": 50, "guidance_scale": 4.0}

    def __init__(self, path: str, transformer_dtype=torch.float32, frozen_dtype=torch.bfloat16,
                 max_sequence_length: int = 512, revision=None):
        self.path = path
        self.frozen_dtype = frozen_dtype
        self.max_sequence_length = max_sequence_length
        kw = dict(revision=revision)
        self.tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer", **kw)
        self.text_encoder = Qwen3ForCausalLM.from_pretrained(path, subfolder="text_encoder", torch_dtype=frozen_dtype, **kw)
        self.vae = AutoencoderKLFlux2.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32, **kw)
        self.transformer = Flux2Transformer2DModel.from_pretrained(
            path, subfolder="transformer", torch_dtype=transformer_dtype, **kw)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler", **kw)
        self._set_grid(self.scheduler)
        for m in (self.text_encoder, self.vae):
            m.requires_grad_(False).eval()

    def to_device(self, device):
        self.text_encoder.to(device)
        self.vae.to(device)
        self.device = device

    @torch.no_grad()
    def encode_images(self, pixel_values):
        lat = self.vae.encode(pixel_values.to(self.device, torch.float32)).latent_dist.mode()
        lat = P._patchify_latents(lat)
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(lat)
        std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(lat)
        return ((lat - mean) / std).float()

    @torch.no_grad()
    def encode_text(self, captions):
        emb = P._get_qwen3_prompt_embeds(self.text_encoder, self.tokenizer, list(captions),
                                         dtype=self.frozen_dtype, device=self.device,
                                         max_sequence_length=self.max_sequence_length)
        return {"encoder_hidden_states": emb, "txt_ids": P._prepare_text_ids(emb).to(self.device)}

    def predict(self, model, z, k, cond):
        b, c, h, w = z.shape
        dtype = next(model.parameters()).dtype
        tokens = P._pack_latents(z).to(dtype)  # [B, h*w, C], raster order
        img_ids = P._prepare_latent_ids(z).to(z.device)
        out = model(hidden_states=tokens, timestep=self.sigma(k).to(dtype), guidance=None,
                    encoder_hidden_states=cond["encoder_hidden_states"].to(dtype),
                    txt_ids=cond["txt_ids"], img_ids=img_ids, return_dict=False)[0]
        return out[:, : h * w].permute(0, 2, 1).reshape(b, c, h, w)

    def pipeline(self, transformer):
        sched = FlowMatchEulerDiscreteScheduler.from_config(self.scheduler.config)
        return Flux2KleinPipeline(scheduler=sched, vae=self.vae, text_encoder=self.text_encoder,
                                  tokenizer=self.tokenizer, transformer=transformer)
