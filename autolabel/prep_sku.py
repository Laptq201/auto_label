"""Pick N SKU-110K test images (finedet/sku110k parquet, box GT) and write jpg + gt.json (COCO, boxes only).
Images alternate between the dev (tuning) and test (held out) splits.

Reads only the needed parquet row groups over HTTP. Images are resized so the long side is
--max-side, and GT boxes are scaled with them.

  python -m autolabel.prep_sku --n 10 --seed 0 --out data/pilot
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
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--row-group", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import fsspec
    import pyarrow.parquet as pq
    f = fsspec.open(URL.format(a.shard), "rb", block_size=2**22).open()
    t = pq.ParquetFile(f).read_row_group(a.row_group).to_pylist()
    rng = np.random.default_rng(a.seed)
    idx = sorted(rng.choice(len(t), size=min(a.n, len(t)), replace=False).tolist())
    os.makedirs(a.out, exist_ok=True)
    gt = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "product"}]}
    for i in idx:
        r = t[i]
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        s = min(1.0, a.max_side / max(img.size))
        if s < 1:
            img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
        name = os.path.splitext(os.path.basename(r["image"]["path"] or f"img_{i}"))[0] + ".jpg"
        img.save(os.path.join(a.out, name), quality=92)
        sx, sy = img.width / r["width"], img.height / r["height"]
        boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in r["objects"]["bbox"]]
        n = len(gt["images"]) + 1
        gt["images"].append({"id": n, "file_name": name, "width": img.width, "height": img.height,
                             "split": "dev" if n % 2 else "test",
                             "source": f"finedet/sku110k test shard {a.shard} rg {a.row_group} row {i}"})
        for b in boxes:
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": n, "category_id": 1,
                                      "bbox": [round(v, 1) for v in b], "area": round(b[2] * b[3], 1),
                                      "iscrowd": 0})
        print(name, img.size, len(boxes))
    json.dump(gt, open(os.path.join(a.out, "gt.json"), "w"))


if __name__ == "__main__":
    main()
