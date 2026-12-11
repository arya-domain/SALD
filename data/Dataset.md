# Dataset_SALD

Image-caption datasets used in the SALD paper (arXiv 2610.01496), stored as parquet with one fixed resolution per dataset.

In the split dropdown, `full` holds every row of every dataset. The other splits are named `<resolution>_<dataset>_<split>`.

## Splits

| Dataset | Resolution | Splits |
|---|---|---|
| CUB200 | 512 | `512_CUB200_train`, `512_CUB200_val` |
| Oxford Flower | 512 | `512_Oxford_flower_train`, `512_Oxford_flower_val` |
| COCO | 512 | `512_COCO_train`, `512_COCO_val` |
| Flickr8k | 512 | `512_Flickr8k_train`, `512_Flickr8k_val` |
| Multigen | 512 | `512_Multigen_train`, `512_Multigen_val` |
| Magick | 1024 | `1024_Magick_train`, `1024_Magick_val` |
| DALLE3 | 1024 | `1024_DALLE3_train`, `1024_DALLE3_val` |

`full` points at the same parquet files as the splits above, so nothing is stored twice.

## Columns

| column | meaning |
|---|---|
| `image` | JPEG, square, at the resolution in the split name |
| `text` | first caption of the image |
| `captions` | all captions of the image, as a list (one entry when the source has only one) |
| `dataset` | dataset name |
| `resolution` | 512 or 1024 |
| `split` | `train` or `val` |
| `source_file` | path of the original image inside the source dataset |

Images are resized so the short side equals the resolution, then center-cropped to a square. COCO keeps its official train and val folders. The other datasets use a random 10% val split, drawn with seed 0. Images without a caption were dropped.

Files are stored as `data/<resolution>_<dataset>_<split>/*.parquet`.

## Download

Install the tools:

```bash
pip install -U huggingface_hub datasets
```

### Everything (the `full` split)

```bash
hf download surjo0/Dataset_SALD --repo-type dataset --local-dir ./Dataset_SALD
```

### One dataset

Both splits of Oxford Flower:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "data/512_Oxford_flower_*/*" --local-dir ./Dataset_SALD
```

One split only:

```bash
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "data/512_Oxford_flower_val/*" --local-dir ./Dataset_SALD
```

For another dataset, change the folder name, for example `data/1024_DALLE3_*/*`.

### One resolution

```bash
# all 512 datasets
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "data/512_*/*" --local-dir ./Dataset_SALD

# all 1024 datasets
hf download surjo0/Dataset_SALD --repo-type dataset \
  --include "data/1024_*/*" --local-dir ./Dataset_SALD
```

### Same thing in Python

```python
from huggingface_hub import snapshot_download

REPO = "surjo0/Dataset_SALD"

# everything
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD")

# one dataset
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD",
                  allow_patterns=["data/512_Oxford_flower_*/*"])

# one resolution
snapshot_download(REPO, repo_type="dataset", local_dir="./Dataset_SALD",
                  allow_patterns=["data/1024_*/*"])
```

## Load

Load one split without downloading the others:

```python
from datasets import load_dataset

ds = load_dataset(
    "parquet",
    data_files={"val": "hf://datasets/surjo0/Dataset_SALD/data/512_Oxford_flower_val/*.parquet"},
    split="val",
)
print(ds[0]["text"])        # first caption
print(ds[0]["captions"])    # all captions
ds[0]["image"]              # PIL image
```

Stream a split (works for `full` too):

```python
ds = load_dataset("surjo0/Dataset_SALD", split="512_COCO_train", streaming=True)
print(next(iter(ds))["text"])
```

`load_dataset("surjo0/Dataset_SALD", split="...")` without `streaming=True` downloads every split before it returns, so use one of the two forms above when you only need one.

## Notes

- Log in (`hf auth login`) or set `HF_TOKEN` for large downloads to avoid rate limits.
- Check each source dataset's licence before reusing its images.
