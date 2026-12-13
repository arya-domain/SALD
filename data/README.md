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

## Train on the demo dataset
```bash
DATA=data/flickr1k bash run.sh
```
Trains SALD on SANA 0.6B (512), then evaluates on `caption_val.json`. Results go to `results/flickr1k/`. For a quick check, lower the number of steps:
```bash
DATA=data/flickr1k STEPS=100 EVAL=0 bash run.sh
```
