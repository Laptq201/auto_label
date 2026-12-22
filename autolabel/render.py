"""Final segment output: whole-object masks, each with an id drawn at a point inside the mask.

  python -m autolabel.render runs/pilot1/seg/V2_tiled_product --images data/pilot \
      --threshold 0.6 --out runs/pilot1/final

Writes <stem>.json (id, label, score, center, area, size, rle) and <stem>.jpg per image.
center is the mask's most interior point, so it is always on the object, even for L shapes.
"""
import argparse
import colorsys
import glob
import json
import os

import cv2
import numpy as np

from .common import rle_decode


def interior_point(mask):
    """(x, y, radius) of the point furthest from the mask border, in crop coordinates."""
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(x), int(y), float(d[y, x])


def finalize(doc, threshold):
    """Filter by score, number ids 1..N top-to-bottom, and add the interior center point."""
    keep = sorted((s for s in doc["segments"] if s["score"] >= threshold),
                  key=lambda s: (s["bbox"][1], s["bbox"][0]))
    segs = []
    for i, s in enumerate(keep, start=1):
        x, y, _ = interior_point(rle_decode(s["rle"], *s["size"]))
        segs.append({**s, "id": i, "center": [s["bbox"][0] + x, s["bbox"][1] + y]})
    return {**doc, "threshold": threshold, "n_segments": len(segs), "segments": segs}


def draw(img_bgr, doc, alpha=0.45):
    """Tinted masks with outlines, then ids at the centers."""
    out = img_bgr.copy()
    for s in sorted(doc["segments"], key=lambda s: -s["area"]):
        m = rle_decode(s["rle"], *s["size"])
        x1, y1, x2, y2 = s["bbox"]
        rgb = colorsys.hsv_to_rgb((s["id"] * 0.618034) % 1.0, 0.85, 1.0)
        color = np.array(rgb[::-1]) * 255
        sub = out[y1:y2, x1:x2]
        sub[m] = (sub[m] * (1 - alpha) + color * alpha).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, color.tolist(), 3, offset=(x1, y1))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for s in doc["segments"]:
        txt = str(s["id"])
        scale = float(np.clip(min(s["size"]) / 90, 0.45, 1.3))
        (w, h), _ = cv2.getTextSize(txt, font, scale, 2)
        org = (int(s["center"][0] - w / 2), int(s["center"][1] + h / 2))
        cv2.putText(out, txt, org, font, scale, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, txt, org, font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg_dir")
    ap.add_argument("--images", required=True)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.seg_dir, "*.json"))):
        doc = finalize(json.load(open(f)), a.threshold)
        stem = os.path.splitext(doc["image"])[0]
        json.dump(doc, open(os.path.join(a.out, stem + ".json"), "w"))
        img = cv2.imread(os.path.join(a.images, doc["image"]))
        cv2.imwrite(os.path.join(a.out, stem + ".jpg"), draw(img, doc), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(stem, doc["n_segments"])


if __name__ == "__main__":
    main()
