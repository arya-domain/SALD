"""PixArt-Sigma DDPM adapter (epsilon prediction with learned variance; paper Appendix B).

The transformer outputs 2C channels (epsilon and variance). As in the PixArt fine-tuning recipe
without a VLB term, only the epsilon half enters the loss; SALD uses the epsilon residual.
"""

from __future__ import annotations

import torch
from diffusers import AutoencoderKL, DDPMScheduler, PixArtSigmaPipeline, PixArtTransformer2DModel
from transformers import T5EncoderModel, T5Tokenizer

from .base import DDPMAdapter


class PixArtSigmaAdapter(DDPMAdapter):
    sample_kwargs = {"num_inference_steps": 20, "guidance_scale": 5.0}

    def __init__(self, path: str, base_path: str, transformer_dtype=torch.float32,
                 frozen_dtype=torch.bfloat16, max_sequence_length: int = 300,
                 text_like_inference: bool = True, revision=None, base_revision=None):
        self.path, self.base_path, self.base_revision = path, base_path, base_revision
        bkw = dict(revision=base_revision)
        self.frozen_dtype = frozen_dtype
        self.max_sequence_length = max_sequence_length
        self.clean_caption = text_like_inference  # PixArtSigmaPipeline.__call__ default is clean_caption=True
        self.tokenizer = T5Tokenizer.from_pretrained(base_path, subfolder="tokenizer", **bkw)
        self.text_encoder = T5EncoderModel.from_pretrained(base_path, subfolder="text_encoder", torch_dtype=frozen_dtype, **bkw)
        # SDXL VAE: keep it in float32 (it overflows in half precision).
        self.vae = AutoencoderKL.from_pretrained(base_path, subfolder="vae", torch_dtype=torch.float32, **bkw)
        self.transformer = PixArtTransformer2DModel.from_pretrained(
            path, subfolder="transformer", torch_dtype=transformer_dtype, revision=revision)
        self.scheduler = DDPMScheduler.from_pretrained(base_path, subfolder="scheduler", **bkw)
        self._set_schedule(self.scheduler)
        for m in (self.text_encoder, self.vae):
            m.requires_grad_(False).eval()
        self._text_pipe = PixArtSigmaPipeline(tokenizer=self.tokenizer, text_encoder=self.text_encoder,
                                              vae=None, transformer=None, scheduler=self.scheduler)

    def to_device(self, device):
        self.text_encoder.to(device)
        self.vae.to(device)
        self.device = device

    @torch.no_grad()
    def encode_images(self, pixel_values):
        lat = self.vae.encode(pixel_values.to(self.device, torch.float32)).latent_dist.sample()
        return (lat * self.vae.config.scaling_factor).float()

    @torch.no_grad()
    def encode_text(self, captions):
        emb, mask, _, _ = self._text_pipe.encode_prompt(
            list(captions), do_classifier_free_guidance=False, device=self.device,
            max_sequence_length=self.max_sequence_length, clean_caption=self.clean_caption)
        return {"encoder_hidden_states": emb, "encoder_attention_mask": mask}

    def predict(self, model, z, k, cond):
        dtype = next(model.parameters()).dtype
        out = model(hidden_states=z.to(dtype), timestep=k, return_dict=False,
                    encoder_hidden_states=cond["encoder_hidden_states"].to(dtype),
                    encoder_attention_mask=cond["encoder_attention_mask"],
                    added_cond_kwargs={"resolution": None, "aspect_ratio": None})[0]
        c = z.shape[1]
        return out[:, :c] if out.shape[1] == 2 * c else out

    def pipeline(self, transformer):
        from diffusers import DPMSolverMultistepScheduler
        sched = DPMSolverMultistepScheduler.from_pretrained(self.base_path, subfolder="scheduler",
                                                            revision=self.base_revision)
        return PixArtSigmaPipeline(tokenizer=self.tokenizer, text_encoder=self.text_encoder, vae=self.vae,
                                   transformer=transformer, scheduler=sched)
