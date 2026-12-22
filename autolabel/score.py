"""Score final segments against COCO ground truth, per class, and apply the task's gates.

Uses mask IoU when every GT annotation has a segmentation, box IoU otherwise (reported as "iou_type").
GT annotations with iscrowd=1 mark ignore regions: predictions mostly inside them are not counted.
"""
import contextlib
import io
import json

import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .common import full_rle


def load_gt(path):
    with open(path) as f:
        return json.load(f)


def ann_rle(a, W, H):
    seg = a["segmentation"]
    if isinstance(seg, list):
        return mu.merge(mu.frPyObjects(seg, H, W))
    return mu.frPyObjects(seg, H, W) if isinstance(seg["counts"], list) else seg


def xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def iou_mats(preds, gts, crowd, W, H, use_mask):
    """IoU and overlap/pred-area matrices, preds x gts."""
    if not preds or not gts:
        z = np.zeros((len(preds), len(gts)))
        return z, z
    if use_mask:
        d, g = [full_rle(p, W, H) for p in preds], [ann_rle(a, W, H) for a in gts]
    else:
        d, g = np.array([xywh(p["bbox"]) for p in preds], float), np.array([a["bbox"] for a in gts], float)
    return np.asarray(mu.iou(d, g, crowd)), np.asarray(mu.iou(d, g, [1] * len(gts)))


def match_image(preds, anns, W, H, use_mask, iou_thr=0.5):
    """Greedy score-ordered matching. Each unmatched prediction is dup, frag, merged or fp."""
    preds = sorted(preds, key=lambda s: -s["score"])
    crowd = [a for a in anns if a.get("iscrowd")]
    gts = [a for a in anns if not a.get("iscrowd")]
    if crowd and preds:
        _, inside = iou_mats(preds, crowd, [1] * len(crowd), W, H, use_mask)
        preds = [p for p, r in zip(preds, inside) if r.max() < 0.5]
    iou, iop = iou_mats(preds, gts, [0] * len(gts), W, H, use_mask)
    taken = np.zeros(len(gts), bool)
    c = {"n_gt": len(gts), "n_pred": len(preds), "tp": 0, "dup": 0, "frag": 0, "merged": 0, "fp": 0,
         "iou_sum": 0.0, "matched": []}
    b = np.array([a["bbox"] for a in gts], float).reshape(-1, 4)
    cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    for i, p in enumerate(preds):
        free = np.where(~taken & (iou[i] >= iou_thr))[0]
        x1, y1, x2, y2 = p["bbox"]
        if len(free):
            j = free[np.argmax(iou[i, free])]
            taken[j] = True
            c["tp"] += 1
            c["matched"].append(gts[j]["id"])
            c["iou_sum"] += float(iou[i, j])
        elif len(gts) and iou[i].max() >= iou_thr:
            c["dup"] += 1
        elif len(gts) and iop[i].max() >= 0.8:
            c["frag"] += 1
        elif ((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)).sum() >= 2:
            c["merged"] += 1
        else:
            c["fp"] += 1
    return c


def summarize(counts):
    t = {k: sum(c[k] for c in counts) for k in counts[0] if k != "matched"}
    rel = [abs(c["n_pred"] - c["n_gt"]) / max(1, c["n_gt"]) for c in counts]
    n = max(1, t["n_pred"])
    return {"images": len(counts), "n_gt": t["n_gt"], "n_pred": t["n_pred"],
            "recall": round(t["tp"] / max(1, t["n_gt"]), 4), "precision": round(t["tp"] / n, 4),
            "matched_iou": round(t["iou_sum"] / max(1, t["tp"]), 4),
            "dup_rate": round(t["dup"] / n, 4), "frag_merge_rate": round((t["frag"] + t["merged"]) / n, 4),
            "count_err": round(float(np.median(rel)), 4)}


def average_precision(items, use_mask, max_dets):
    """items: [(preds, anns, W, H)] of one class. AP at maxDets from the raw precision array:
    COCOeval.summarize() always reports AP at maxDets=100, which caps dense scenes."""
    images, anns, dets = [], [], []
    for i, (preds, gts, W, H) in enumerate(items, start=1):
        images.append({"id": i, "width": W, "height": H})
        for a in gts:
            d = {"id": len(anns) + 1, "image_id": i, "category_id": 1, "bbox": a["bbox"],
                 "area": a.get("area", a["bbox"][2] * a["bbox"][3]), "iscrowd": a.get("iscrowd", 0)}
            if use_mask:
                d["segmentation"] = ann_rle(a, W, H)
            anns.append(d)
        for p in preds:
            d = {"image_id": i, "category_id": 1, "score": p["score"]}
            d.update({"segmentation": full_rle(p, W, H)} if use_mask else {"bbox": xywh(p["bbox"])})
            dets.append(d)
    if not dets or not anns:
        return {"AP": 0.0, "AP50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "x"}]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "segm" if use_mask else "bbox")
        ev.params.maxDets = [1, 100, max_dets]
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"][:, :, :, 0, 2]

    def mean(x):
        x = x[x > -1]
        return round(float(x.mean()), 4) if x.size else 0.0
    return {"AP": mean(prec), "AP50": mean(prec[0])}


HIGHER_IS_BETTER = {"recall", "precision", "matched_iou"}


def gate(metric, value, limits):
    sign = 1 if metric in HIGHER_IS_BETTER else -1
    good, ok = limits
    if sign * value >= sign * good:
        return "PASS"
    return "REVIEW" if sign * value >= sign * ok else "FAIL"


def evaluate(cfg, docs, gt, names=None, with_ap=True, with_matches=False):
    """Per-class metrics + gates over the GT images found in docs (optionally only `names`)."""
    cats = {c["id"]: c["name"] for c in gt["categories"]}
    unknown = set(cats.values()) - set(cfg["classes"])
    if unknown:
        raise ValueError(f"GT categories not in the task config: {sorted(unknown)}")
    use_mask = bool(gt["annotations"]) and all(a.get("segmentation") for a in gt["annotations"])
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs = [i for i in gt["images"] if i["file_name"] in docs and (names is None or i["file_name"] in names)]
    if not imgs:
        raise ValueError("no GT image matches the processed images")
    res = {"iou_type": "mask" if use_mask else "box", "classes": {}}
    for cname in cfg["classes"]:
        if cname not in cats.values():
            continue
        items = [([s for s in docs[i["file_name"]]["segments"] if s["label"] == cname],
                  [a for a in by_img.get(i["id"], []) if cats[a["category_id"]] == cname],
                  i["width"], i["height"]) for i in imgs]
        counts = [match_image(p, a, W, H, use_mask, cfg["eval"]["iou"]) for p, a, W, H in items]
        m = summarize(counts)
        if with_matches:
            m["matched_gt"] = {x for c in counts for x in c["matched"]}
        if with_ap:
            m.update(average_precision(items, use_mask, cfg["eval"]["max_dets"]))
        m["gates"] = {k: gate(k, m[k], v) for k, v in cfg["gates"].items()}
        res["classes"][cname] = m
    return res
