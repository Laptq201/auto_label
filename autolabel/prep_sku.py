"""Pick SKU-110K test images (finedet/sku110k parquet, box GT) and write jpg + gt.json (COCO, boxes only).

Reads only the needed parquet row groups over HTTP. Images are resized so the long side is --max-side,
and GT boxes are scaled with them. --sources lists shard:row_group pairs; --n images come from each.

  python -m autolabel.prep_sku --n 10 --sources 1:5 2:5 --split test --out data/holdout
"""
import argparse
import io
import json
import os

import numpy as np
from PIL import Image

URL = "https://huggingface.co/datasets/finedet/sku110k/resolve/main/data/test-0000{}-of-00003.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="images per source")
    ap.add_argument("--sources", nargs="+", default=["0:0"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["alternate", "dev", "test"], default="alternate",
                    help="alternate: dev, test, dev, ...")
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import fsspec
    import pyarrow.parquet as pq
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    gt = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "product"}]}
    for src in a.sources:
        shard, rg = map(int, src.split(":"))
        f = fsspec.open(URL.format(shard), "rb", block_size=2**22).open()
        t = pq.ParquetFile(f).read_row_group(rg).to_pylist()
        for i in sorted(rng.choice(len(t), size=min(a.n, len(t)), replace=False).tolist()):
            r = t[i]
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            s = min(1.0, a.max_side / max(img.size))
            if s < 1:
                img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
            name = os.path.splitext(os.path.basename(r["image"]["path"] or f"img_{shard}_{rg}_{i}"))[0] + ".jpg"
            img.save(os.path.join(a.out, name), quality=92)
            sx, sy = img.width / r["width"], img.height / r["height"]
            n = len(gt["images"]) + 1
            split = a.split if a.split != "alternate" else ("dev" if n % 2 else "test")
            gt["images"].append({"id": n, "file_name": name, "width": img.width, "height": img.height,
                                 "split": split, "source": f"finedet/sku110k test shard {shard} rg {rg} row {i}"})
            for b in r["objects"]["bbox"]:
                b = [round(b[0] * sx, 1), round(b[1] * sy, 1), round(b[2] * sx, 1), round(b[3] * sy, 1)]
                gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": n, "category_id": 1,
                                          "bbox": b, "area": round(b[2] * b[3], 1), "iscrowd": 0})
            print(name, img.size, len(r["objects"]["bbox"]))
    with open(os.path.join(a.out, "gt.json"), "w") as f:
        json.dump(gt, f)


if __name__ == "__main__":
    main()
