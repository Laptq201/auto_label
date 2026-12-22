"""CPU step: raw detections -> final labelled segments, driven only by the task config."""
import json
import os

import cv2
import numpy as np

from .common import dedup_greedy, inter_area, rle_decode, to_json
from .predict import raw_path, read_gz


def interior_point(mask):
    """(x, y, radius) of the point furthest from the mask border, in crop coordinates."""
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(x), int(y), float(d[y, x])


def load_raw(out, image_name, prompts):
    """{prompt: [segments with decoded masks]} above each prompt's threshold, and the image size."""
    res, size = {}, None
    for prompt, thr in prompts.items():
        doc = read_gz(raw_path(out, prompt, image_name))
        size = doc["size"]
        res[prompt] = [{**s, "mask": rle_decode(s["rle"], *s["size"]), "prompt": prompt}
                       for s in doc["segments"] if s["score"] >= thr]
    return res, size


def same_region(a, b, iou):
    i = inter_area(a, b)
    return i > 0 and i / (a["area"] + b["area"] - i) > iou


def shape_filter(segs, p):
    segs = [s for s in segs if s["area"] >= p["min_area"]]
    if p["min_area_rel"] and segs:
        med = float(np.median([s["area"] for s in segs]))
        segs = [s for s in segs if s["area"] >= p["min_area_rel"] * med]
    if p["min_thickness"]:
        segs = [s for s in segs
                if 2 * interior_point(s["mask"])[2] / np.sqrt(s["area"]) >= p["min_thickness"]]
    return segs


def postprocess_image(cfg, out, image_name):
    p = cfg["postprocess"]
    excl_prompts = cfg["exclude"]["prompts"] or {}
    excluded, size = load_raw(out, image_name, excl_prompts) if excl_prompts else ({}, None)
    # A prompt only counts when the image has at least one clear detection of it; then its weaker ones count too.
    excluded = [s for v in excluded.values() for s in v
                if max(x["score"] for x in v) >= cfg["exclude"]["present_score"]]
    n = {"excluded": 0, "deduped": 0, "shape": 0}
    per_class = {}
    for cname, c in cfg["classes"].items():
        raw, size = load_raw(out, image_name, c["prompts"])
        segs = [s for v in raw.values() for s in v]
        k = len(segs)
        segs = [s for s in segs if not any(same_region(s, e, cfg["exclude"]["iou"]) for e in excluded)]
        n["excluded"] += k - len(segs)
        k = len(segs)
        segs = dedup_greedy(segs, p["dedup_ios"])       # inside one class only: other classes may nest
        n["deduped"] += k - len(segs)
        k = len(segs)
        per_class[cname] = shape_filter(segs, p)
        n["shape"] += k - len(per_class[cname])
        for s in per_class[cname]:
            s["label"] = cname
    for group in p["exclusive_classes"]:
        kept = {id(s) for s in dedup_greedy([s for c in group for s in per_class[c]], p["dedup_ios"])}
        for c in group:
            per_class[c] = [s for s in per_class[c] if id(s) in kept]
    segs = sorted((s for v in per_class.values() for s in v), key=lambda s: (s["bbox"][1], s["bbox"][0]))
    rows = to_json(segs, None)
    for i, (r, s) in enumerate(zip(rows, segs), start=1):
        x, y, _ = interior_point(s["mask"])
        margin = s["score"] - cfg["classes"][s["label"]]["prompts"][s["prompt"]]
        r.update(id=i, label=s["label"], prompt=s["prompt"], margin=round(margin, 4),
                 center=[s["bbox"][0] + x, s["bbox"][1] + y])
    return {"image": image_name, "size": size, "task": cfg["task"], "n_segments": len(rows),
            "removed": n, "segments": rows}


def postprocess(cfg, out, image_names):
    docs = {}
    dst = os.path.join(out, "final")
    os.makedirs(dst, exist_ok=True)
    for name in image_names:
        docs[name] = postprocess_image(cfg, out, name)
        with open(os.path.join(dst, os.path.splitext(name)[0] + ".json"), "w") as f:
            json.dump(docs[name], f)
    return docs


def review_order(docs):
    """Images most worth a human look first: share of segments barely above their threshold."""
    rows = []
    for name, d in docs.items():
        s = d["segments"]
        unsure = sum(x["margin"] < 0.1 for x in s) / max(1, len(s))
        rows.append({"image": name, "segments": len(s), "unsure_share": round(unsure, 3)})
    return sorted(rows, key=lambda r: (r["segments"] > 0, -r["unsure_share"]))
