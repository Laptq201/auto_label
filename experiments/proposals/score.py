"""Compare proposal files on CPU. Protocol fixed before the first run:

- GT box counts as found when some proposal has IoU >= 0.5 with it.
- "missed" = GT with no SAM3 candidate (prompts product + box, score >= 0.1) at IoU >= 0.5.
- Proposals of one image are merged with NMS 0.7 and cut to the K best, K = 100, 300, 900.
- Main number: share of missed GT found at K = 300 and 900. Cost: share of proposals new to SAM3 that hit any GT.

Usage: score.py <data dir with gt.json> <SAM3 run dir> <name=file.json> ...
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import json  # noqa: E402

from autolabel.post import postprocess_image  # noqa: E402,F401
from autolabel.predict import raw_path, read_gz  # noqa: E402


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return i / np.maximum(area(a)[:, None] + area(b)[None] - i, 1e-9)


def nms(p, thr=0.7, keep_max=900):
    p = p[np.argsort(-p[:, 4])]
    kept = []
    while len(p) and len(kept) < keep_max:
        kept.append(p[0])
        p = p[1:][iou(p[:1, :4], p[1:, :4])[0] <= thr]
    return np.array(kept).reshape(-1, 5)


def main(data, run, files):
    gt = json.load(open(os.path.join(data, "gt.json")))
    G, S = {}, {}
    for i in gt["images"]:
        n = i["file_name"]
        G[n] = np.array([[x, y, x + w, y + h] for a in gt["annotations"] if a["image_id"] == i["id"]
                         for x, y, w, h in [a["bbox"]]])
        S[n] = np.array([s["bbox"] for p in ("product", "box") for s in read_gz(raw_path(run, p, n))["segments"]
                         if s["score"] >= 0.1])
    miss = {n: iou(S[n], G[n]).max(0) < 0.5 for n in G}
    hard = max(miss, key=lambda n: miss[n].sum())
    total, nm = sum(map(len, G.values())), sum(int(m.sum()) for m in miss.values())
    print(f"GT {total}, missed by SAM3 {nm} ({hard}: {miss[hard].sum()})")
    print("| model | view | K | recall all | missed found | in " + hard + " | elsewhere | new boxes hitting GT |")
    print("|---|---|---|---|---|---|---|---|")
    for spec in files:
        name, f = spec.split("=")
        P = json.load(open(f))
        for view in ("full", "tiles", "both"):
            boxes = {n: nms(np.array(P[n]["full"] * (view != "tiles") + P[n]["tiles"] * (view != "full")).reshape(-1, 5))
                     for n in G}
            for K in (100, 300, 900):
                a = m = h = new = hit = 0
                for n in G:
                    b = boxes[n][:K, :4]
                    M = iou(b, G[n])
                    ok = M.max(0) >= 0.5 if len(b) else np.zeros(len(G[n]), bool)
                    a, m = a + ok.sum(), m + (ok & miss[n]).sum()
                    h += (ok & miss[n]).sum() * (n == hard)
                    fresh = iou(b, S[n]).max(1) < 0.5 if len(b) else np.zeros(0, bool)
                    new, hit = new + fresh.sum(), hit + (M.max(1)[fresh] >= 0.5).sum() if len(b) else hit
                print(f"| {name} | {view} | {K} | {a / total:.3f} | {m}/{nm} | {h}/{miss[hard].sum()} "
                      f"| {m - h}/{nm - miss[hard].sum()} | {hit}/{new} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
