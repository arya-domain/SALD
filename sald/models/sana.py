"""SANA (0.6B / 1.6B) flow-matching adapter."""

from __future__ import annotations

import inspect

import torch
from diffusers import AutoencoderDC, FlowMatchEulerDiscreteScheduler, SanaPipeline, SanaTransformer2DModel
from transformers import AutoModel, AutoTokenizer

from .base import FlowAdapter


class SanaAdapter(FlowAdapter):
    sample_kwargs = {"num_inference_steps": 20, "guidance_scale": 5.0}

    def __init__(self, path: str, transformer_dtype=torch.float32, frozen_dtype=torch.bfloat16,
                 max_sequence_length: int = 300, text_like_inference: bool = True, revision=None):
        self.path, self.revision = path, revision
        self.frozen_dtype = frozen_dtype
        self.max_sequence_length = max_sequence_length
        kw = dict(revision=revision)
        self.tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer", **kw)
        self.text_encoder = AutoModel.from_pretrained(path, subfolder="text_encoder", torch_dtype=frozen_dtype, **kw)
        self.vae = AutoencoderDC.from_pretrained(path, subfolder="vae", torch_dtype=frozen_dtype, **kw)
        self.transformer = SanaTransformer2DModel.from_pretrained(
            path, subfolder="transformer", torch_dtype=transformer_dtype, **kw)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler", **kw)
        self._set_grid(self.scheduler)
        for m in (self.text_encoder, self.vae):
            m.requires_grad_(False).eval()
        # Encode training captions exactly as SanaPipeline.__call__ does at inference
        # (complex human instruction + select_index), unless disabled.
        self.chi = (inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
                    if text_like_inference else None)
        self._text_pipe = SanaPipeline(tokenizer=self.tokenizer, text_encoder=self.text_encoder,
                                       vae=None, transformer=None, scheduler=self.scheduler)

    def to_device(self, device):
        self.text_encoder.to(device)
        self.vae.to(device)
        self.device = device

    @torch.no_grad()
    def encode_images(self, pixel_values):
        lat = self.vae.encode(pixel_values.to(self.device, self.frozen_dtype)).latent
        return (lat * self.vae.config.scaling_factor).float()

    @torch.no_grad()
    def encode_text(self, captions):
        emb, mask, _, _ = self._text_pipe.encode_prompt(
            list(captions), do_classifier_free_guidance=False, device=self.device,
            max_sequence_length=self.max_sequence_length, complex_human_instruction=self.chi,
            clean_caption=False)
        return {"encoder_hidden_states": emb, "encoder_attention_mask": mask}

    def predict(self, model, z, k, cond):
        t = self.sigma(k) * self.scheduler.config.num_train_timesteps  # SANA takes t = sigma * 1000
        dtype = next(model.parameters()).dtype
        return model(hidden_states=z.to(dtype), timestep=t, return_dict=False,
                     encoder_hidden_states=cond["encoder_hidden_states"].to(dtype),
                     encoder_attention_mask=cond["encoder_attention_mask"])[0]

    def pipeline(self, transformer):
        # Sample with the checkpoint's own scheduler (DPM-Solver++, flow_shift=3), as at evaluation time.
        # Training reads the same config through FlowMatchEulerDiscreteScheduler, which ignores flow_shift,
        # so the TRAINING sigma grid is unshifted -- identical to V1 / the paper's runs.
        from diffusers import DPMSolverMultistepScheduler
        sched = DPMSolverMultistepScheduler.from_pretrained(self.path, subfolder="scheduler", revision=self.revision)
        return SanaPipeline(tokenizer=self.tokenizer, text_encoder=self.text_encoder, vae=self.vae,
                            transformer=transformer, scheduler=sched)
