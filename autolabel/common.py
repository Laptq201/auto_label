"""Shared helpers: crop RLE, mask overlap, dedup.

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


def dedup_greedy(segs, ios_thr=0.6):
    """Score-ordered, non-transitive dedup: drop a segment whose overlap / smaller area with an
    already kept one exceeds ios_thr. Never unions masks, so neighbours cannot chain."""
    kept = []
    for s in sorted(segs, key=lambda d: -d["score"]):
        if all(inter_area(s, k) / max(1, min(s["area"], k["area"])) <= ios_thr for k in kept):
            kept.append(s)
    return kept


def full_rle(seg, W, H):
    """Compressed COCO RLE on the full image, built from a segment's crop RLE without a full canvas."""
    from pycocotools import mask as mu
    h, w = seg["size"]
    x1, y1 = seg["bbox"][:2]
    cols = np.zeros((H, w), dtype=np.uint8)
    cols[y1:y1 + h] = rle_decode(seg["rle"], h, w)
    counts = rle_encode(cols)
    counts[0] += x1 * H
    tail = (W - x1 - w) * H
    if tail:
        if len(counts) % 2:       # odd length: the last run is zeros
            counts[-1] += tail
        else:
            counts.append(tail)
    return mu.frPyObjects({"size": [H, W], "counts": counts}, H, W)


def to_json(segs, label):
    out = []
    for k in segs:
        x1, y1, x2, y2 = k["bbox"]
        out.append({"id": len(out), "label": label, "score": round(k["score"], 4),
                    "members": k["members"], "bbox": [x1, y1, x2, y2],
                    "size": [int(y2 - y1), int(x2 - x1)], "area": int(k["area"]),
                    "rle": rle_encode(k["mask"])})
    return out
