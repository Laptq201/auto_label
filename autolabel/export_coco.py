"""Final segments -> one COCO instance file (full-image compressed RLE, xywh boxes)."""
from pycocotools import mask as mu

from .common import full_rle


def to_coco(cfg, docs):
    cats = {n: i for i, n in enumerate(cfg["classes"], start=1)}
    images, anns = [], []
    for img_id, d in enumerate(docs.values(), start=1):
        W, H = d["size"]
        images.append({"id": img_id, "file_name": d["image"], "width": W, "height": H})
        for s in d["segments"]:
            rle = full_rle(s, W, H)
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": cats[s["label"]],
                         "bbox": [float(v) for v in mu.toBbox(rle)], "area": float(mu.area(rle)), "iscrowd": 0,
                         "segmentation": {"size": rle["size"], "counts": rle["counts"].decode("ascii")},
                         "attributes": {"segment_id": s["id"], "score": s["score"], "center": s["center"]}})
    return {"images": images, "annotations": anns,
            "categories": [{"id": i, "name": n} for n, i in cats.items()]}
