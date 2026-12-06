"""Image-caption data.

On-disk layout (same as V1, so existing datasets work):

    <data_dir>/<caption_file>     JSON {"relative/image/path.jpg": ["caption 1", "caption 2", ...], ...}
    <data_dir>/<images_dir>/...   images

Every (image, caption) pair is one training example; `image_id` indexes the IMAGE, so all captions
of an image share one TAM memory entry (paper Appendix "TAM Memory Usage").
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms


class ImageCaptionDataset(Dataset):
    def __init__(self, data_dir: str, caption_file: str, images_dir: str = "images", resolution: int = 512,
                 max_captions_per_image: int = 5, random_flip: bool = True):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / images_dir
        with open(self.data_dir / caption_file, encoding="utf-8") as f:
            data = json.load(f)
        self.images: list[str] = []
        self.pairs: list[tuple[int, str]] = []
        for rel, caps in data.items():
            caps = [caps] if isinstance(caps, str) else caps
            caps = [c for c in caps if c and c.strip()][:max_captions_per_image]
            if not caps:
                continue
            image_id = len(self.images)
            self.images.append(rel)
            self.pairs.extend((image_id, c) for c in caps)
        t = [transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
             transforms.CenterCrop(resolution)]
        if random_flip:
            t.append(transforms.RandomHorizontalFlip(0.5))
        t += [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
        self.transform = transforms.Compose(t)

    @property
    def num_images(self) -> int:
        return len(self.images)

    def __len__(self) -> int:
        return len(self.pairs)

    def image_path(self, image_id: int) -> Path:
        p = self.images_dir / self.images[image_id]
        return p if p.exists() else self.data_dir / self.images[image_id]

    def __getitem__(self, i: int) -> dict:
        image_id, caption = self.pairs[i]
        with Image.open(self.image_path(image_id)) as img:
            pixels = self.transform(exif_transpose(img).convert("RGB"))
        return {"pixel_values": pixels, "caption": caption, "image_id": image_id}


def collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "caption": [b["caption"] for b in batch],
        "image_id": torch.tensor([b["image_id"] for b in batch], dtype=torch.long),
    }
