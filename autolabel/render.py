"""Draw final segments: tinted whole-object masks with the id at a point inside each mask."""
import colorsys

import cv2
import numpy as np

from .common import rle_decode


def draw(img_bgr, doc, alpha=0.45):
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
