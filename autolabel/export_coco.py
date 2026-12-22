"""Convert segments.json (crop-relative, uncompressed RLE, xyxy) to COCO instance annotations.

Each mask is pasted on a full H x W canvas and re-encoded with pycocotools (compressed RLE, string
counts), bbox becomes xywh, iscrowd=0. Writes a GT-style file and a results-style file.

  python -m autolabel.export_coco runs/<run>/<variant> --out coco.json
"""
import argparse
import glob
import json
import os

import numpy as np

from .common import rle_decode


def segment_full_mask(s, W, H):
    h, w = s["size"]
    x1, y1 = s["bbox"][0], s["bbox"][1]
    full = np.zeros((H, W), dtype=np.uint8)
    full[y1:y1 + h, x1:x1 + w] = rle_decode(s["rle"], h, w)
    return full


def to_coco(seg_docs):
    from pycocotools import mask as mask_utils
    images, anns, results, cats = [], [], [], {}
    for img_id, d in enumerate(seg_docs, start=1):
        W, H = d["size"]
        images.append({"id": img_id, "file_name": os.path.basename(d["image"]), "width": W, "height": H})
        for s in d["segments"]:
            cid = cats.setdefault(s["label"], len(cats) + 1)
            rle = mask_utils.encode(np.asfortranarray(segment_full_mask(s, W, H)))
            rle["counts"] = rle["counts"].decode("ascii")
            x, y, w, h = [float(v) for v in mask_utils.toBbox(rle)]
            area = float(mask_utils.area(rle))
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": cid, "segmentation": rle,
                         "bbox": [x, y, w, h], "area": area, "iscrowd": 0})
            results.append({"image_id": img_id, "category_id": cid, "segmentation": rle, "score": s["score"]})
    categories = [{"id": i, "name": n} for n, i in cats.items()]
    return {"images": images, "annotations": anns, "categories": categories}, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg_dir", help="dir with *.json segment files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    docs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.seg_dir, "*.json")))]
    coco, results = to_coco(docs)
    json.dump(coco, open(a.out, "w"))
    json.dump(results, open(a.out.replace(".json", "_results.json"), "w"))
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} annotations -> {a.out}")


if __name__ == "__main__":
    main()
