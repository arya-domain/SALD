"""Build a small test dataset (Flickr30k 1k test images x 5 captions) in the SALD data layout.

    python data/prepare_flickr1k.py --out data/flickr1k

Writes <out>/images/*.jpg, caption_train.json and caption_val.json (80/20 split by IMAGE, as in the paper).
"""

import argparse
import ast
import csv
import json
import random
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "nlphuji/flickr_1k_test_image_text_retrieval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    csv_path = hf_hub_download(REPO, "test_1k_flickr.csv", repo_type="dataset")
    zip_path = hf_hub_download(REPO, "images_flickr_1k_test.zip", repo_type="dataset")
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            name = Path(m.filename).name
            if name.lower().endswith((".jpg", ".jpeg", ".png")) and not m.filename.startswith("__MACOSX"):
                (out / "images" / name).write_bytes(z.read(m))

    caps = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            if (out / "images" / fn).exists():
                caps[fn] = [c.strip() for c in ast.literal_eval(row["raw"])]
    names = sorted(caps)
    random.Random(a.seed).shuffle(names)
    n_val = int(round(len(names) * a.val_fraction))
    val, train = names[:n_val], names[n_val:]
    (out / "caption_train.json").write_text(json.dumps({n: caps[n] for n in sorted(train)}, indent=1))
    (out / "caption_val.json").write_text(json.dumps({n: caps[n] for n in sorted(val)}, indent=1))
    print(f"{len(names)} images -> train {len(train)} / val {len(val)} in {out}")


if __name__ == "__main__":
    main()
