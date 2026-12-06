# Data

## Format
```
<dataset>/
├── caption_train.json     {"img.jpg": ["caption 1", "caption 2", ...], ...}
├── caption_val.json       same format, used for evaluation
└── images/
```

## Demo dataset
* Flickr 1k: 1,000 images × 5 captions, 80/20 split ([source](https://huggingface.co/datasets/nlphuji/flickr_1k_test_image_text_retrieval))
* For checking the setup only, not for reproducing the paper
```bash
.venv/bin/python data/prepare_flickr1k.py --out data/flickr1k
```

## Paper datasets (coming soon)
| Resolution | Dataset | Split |
| :--- | :--- | :--- |
| 512 | COCO 2017 | train / val2017 |
| 512 | MultiGen-20M | train / COCO val2017 |
| 512 | Flickr8k, CUB-200-2011, Oxford 102 Flowers | 80 / 20 |
| 1024 | MAGICK, DALL·E 3 1M | 80 / 20 |
