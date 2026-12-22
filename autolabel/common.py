"""Shared helpers: crop RLE, boxes, mask overlap, fragment merging.

Segment dicts in memory: {"mask": bool crop (h, w), "bbox": [x1, y1, x2, y2], "area": int,
"score": float, "members": int}. The mask covers only the bbox crop.
"""
import numpy as np


def rle_encode(mask):
    """Uncompressed COCO-style RLE (column-major) of a crop; first count is zeros."""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    if flat.size == 0:
        return []
    p = np.concatenate([[0], np.flatnonzero(flat[1:] != flat[:-1]) + 1, [flat.size]])
    counts = np.diff(p)
    if flat[0] == 1:
        counts = np.concatenate([[0], counts])
    return [int(c) for c in counts]


def rle_decode(counts, h, w):
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        flat[pos:pos + c] = val
        pos += c
        val = 1 - val
    return flat.reshape((w, h)).T.astype(bool)


def bbox_of(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def make_segment(full_mask, score, offset=(0, 0)):
    """Crop a full-size (or tile-size) mask into a segment dict; offset shifts it into image coords."""
    bb = bbox_of(full_mask)
    if bb is None:
        return None
    crop = full_mask[bb[1]:bb[3], bb[0]:bb[2]]
    ox, oy = offset
    return {"mask": crop, "bbox": [bb[0] + ox, bb[1] + oy, bb[2] + ox, bb[3] + oy],
            "area": int(crop.sum()), "score": float(score), "members": 1}


def inter_area(a, b):
    b1, b2 = a["bbox"], b["bbox"]
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    m1, m2 = a["mask"], b["mask"]
    return int(np.logical_and(m1[iy1 - b1[1]:iy2 - b1[1], ix1 - b1[0]:ix2 - b1[0]],
                              m2[iy1 - b2[1]:iy2 - b2[1], ix1 - b2[0]:ix2 - b2[0]]).sum())


def box_iou(a, b):
    """IoU of two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def union_segments(items):
    x1 = min(k["bbox"][0] for k in items)
    y1 = min(k["bbox"][1] for k in items)
    x2 = max(k["bbox"][2] for k in items)
    y2 = max(k["bbox"][3] for k in items)
    canvas = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for k in items:
        bx1, by1, bx2, by2 = k["bbox"]
        canvas[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] |= k["mask"]
    return {"mask": canvas, "bbox": [x1, y1, x2, y2], "area": int(canvas.sum()),
            "score": max(k["score"] for k in items), "members": sum(k["members"] for k in items)}


def merge_unionfind(kept, iou_thr=0.3, iom_thr=0.6):
    """Original merge of segment_text.py (transitive: can chain neighbours). Kept as baseline V0."""
    n = len(kept)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            inter = inter_area(kept[i], kept[j])
            if inter == 0:
                continue
            a, b = kept[i]["area"], kept[j]["area"]
            if inter / (a + b - inter) > iou_thr or inter / min(a, b) > iom_thr:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(kept[i])
    return [union_segments(g) if len(g) > 1 else g[0] for g in groups.values()]


def dedup_greedy(segs, ios_thr=0.6):
    """Score-ordered, non-transitive dedup: drop a segment whose overlap / smaller area with an
    already kept one exceeds ios_thr. Never unions masks, so neighbours cannot chain."""
    kept = []
    for s in sorted(segs, key=lambda d: -d["score"]):
        if all(inter_area(s, k) / max(1, min(s["area"], k["area"])) <= ios_thr for k in kept):
            kept.append(s)
    return kept


def to_json(segs, label):
    out = []
    for k in segs:
        x1, y1, x2, y2 = k["bbox"]
        out.append({"id": len(out), "label": label, "score": round(k["score"], 4),
                    "members": k["members"], "bbox": [x1, y1, x2, y2],
                    "size": [int(y2 - y1), int(x2 - x1)], "area": int(k["area"]),
                    "rle": rle_encode(k["mask"])})
    return out
