---
pretty_name: Dataset_SALD
configs:
- config_name: CUB200
  data_files:
  - split: train
    path: 512_CUB200_train/**
  - split: val
    path: 512_CUB200_val/**
- config_name: Oxford_flower
  data_files:
  - split: train
    path: 512_Oxford_flower_train/**
  - split: val
    path: 512_Oxford_flower_val/**
- config_name: COCO
  data_files:
  - split: train
    path: 512_COCO_train/**
  - split: val
    path: 512_COCO_val/**
- config_name: Flickr8k
  data_files:
  - split: train
    path: 512_Flickr8k_train/**
  - split: val
    path: 512_Flickr8k_val/**
- config_name: Multigen
  data_files:
  - split: train
    path: 512_Multigen_train/**
  - split: val
    path: 512_Multigen_val/**
- config_name: Magick
  data_files:
  - split: train
    path: 1024_Magick_train/**
  - split: val
    path: 1024_Magick_val/**
- config_name: DALLE3
  data_files:
  - split: train
    path: 1024_DALLE3_train/**
  - split: val
    path: 1024_DALLE3_val/**
---

# Dataset_SALD

Image-caption datasets used in the SALD paper (arXiv 2610.01496). Each dataset is stored at a fixed resolution with a train and a val split, and the original files are kept in `full/`.

## Contents

| Dataset | Resolution | Folders |
|---|---|---|
| CUB200 | 512 | `512_CUB200_train`, `512_CUB200_val` |
| Oxford Flower | 512 | `512_Oxford_flower_train`, `512_Oxford_flower_val` |
| COCO | 512 | `512_COCO_train`, `512_COCO_val` |
| Flickr8k | 512 | `512_Flickr8k_train`, `512_Flickr8k_val` |
| Multigen | 512 | `512_Multigen_train`, `512_Multigen_val` |
| Magick | 1024 | `1024_Magick_train`, `1024_Magick_val` |
| DALLE3 | 1024 | `1024_DALLE3_train`, `1024_DALLE3_val` |

`full/` holds the original, unprocessed files of all seven datasets, one subfolder each (`full/COCO`, `full/DALLE3`, and so on).

Folders are named `<resolution>_<dataset>_<split>`. Inside each one:

```
512_Oxford_flower_val/
├── metadata.jsonl          # {"file_name": "images/0000/0000000.jpg", "text": "<caption>"}
└── images/
    ├── 0000/0000000.jpg
    ├── 0000/0000001.jpg
    └── ...                 # 5000 images per subfolder
```

Images are resized so the short side equals the resolution, then center-cropped to a square. The val split is a random 10% of each dataset, drawn with seed 0.

## Download

Install the tools:

```bash
pip install -U huggingface_hub datasets
```

All commands below download into `./Dataset_SALD`. Change `--local-dir` to put it elsewhere.

### Download everything

All seven datasets at both resolutions, plus `full/`:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset --local-dir ./Dataset_SALD
```

### Download `full` (original files)

All seven datasets:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "full/*" --local-dir ./Dataset_SALD
```

One dataset from `full`, for example COCO:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "full/COCO/*" --local-dir ./Dataset_SALD
```

### Download one specific dataset

Both splits of Oxford Flower:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "512_Oxford_flower_*/*" --local-dir ./Dataset_SALD
```

Only the val split:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "512_Oxford_flower_val/*" --local-dir ./Dataset_SALD
```

For another dataset, change the folder name: `512_CUB200_*`, `512_COCO_*`, `512_Flickr8k_*`, `512_Multigen_*`, `1024_Magick_*`, `1024_DALLE3_*`.

### Download one resolution

All 512 datasets:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "512_*/*" --local-dir ./Dataset_SALD
```

All 1024 datasets:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "1024_*/*" --local-dir ./Dataset_SALD
```

Only the val splits of one resolution:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "512_*_val/*" --local-dir ./Dataset_SALD
```

### Same thing in Python

```python
from huggingface_hub import snapshot_download

REPO = "surjo0/Dataset_SALD"

# everything
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD")

# full only
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD",
                  allow_patterns=["full/*"])

# one dataset
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD",
                  allow_patterns=["512_Oxford_flower_*/*"])

# one resolution
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD",
                  allow_patterns=["1024_*/*"])
```

## Load with `datasets`

Every dataset is a config with `train` and `val` splits. Each row has an `image` column and a `text` column with the caption.

```python
from datasets import load_dataset

ds = load_dataset("surjo0/Dataset_SALD", "Oxford_flower")   # train + val
val = load_dataset("surjo0/Dataset_SALD", "COCO", split="val")

print(val[0]["text"])
val[0]["image"]    # PIL image
```

Config names: `CUB200`, `Oxford_flower`, `COCO`, `Flickr8k`, `Multigen`, `Magick`, `DALLE3`.

## Notes

- For large downloads, log in first (`hf auth login`) or set `HF_TOKEN` to avoid rate limits.
- Files in `full/` keep their original licences. Check each source dataset's terms before reuse.
