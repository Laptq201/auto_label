#!/usr/bin/env python3
"""redraw_segments.py - draw segments.json (COCO RLE) with ids on the image."""
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def rle_decode(counts, h, w):
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        flat[pos:pos + c] = val
        pos += c
        val = 1 - val
    return flat.reshape((w, h)).T.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments_json")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = json.load(open(args.segments_json))
    img = Image.open(args.image).convert("RGB")
    arr = np.array(img).astype(np.float32)
    rng = np.random.default_rng(0)
    for seg in d["segments"]:
        h, w = seg["size"]
        x1, y1, _, _ = seg["bbox"]
        m = rle_decode(seg["rle"], h, w)
        color = rng.integers(60, 255, 3)
        sub = arr[y1:y1 + h, x1:x1 + w]
        sub[m] = sub[m] * 0.5 + color * 0.5
    ov = Image.fromarray(arr.astype(np.uint8))
    dr = ImageDraw.Draw(ov)
    size = max(14, int(img.size[1] / 80))
    font = None
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/root/work/pfrpn-env/lib/python3.10/site-packages/cv2/qt/fonts/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(fp, size)
            break
        except OSError:
            continue
    if font is None and hasattr(ImageFont, "load_default"):
        font = ImageFont.load_default(size=size)
    for seg in d["segments"]:
        h, w = seg["size"]
        x1, y1, _, _ = seg["bbox"]
        m = rle_decode(seg["rle"], h, w)
        ys, xs = np.where(m)
        if len(xs):
            cx, cy = x1 + int(xs.mean()), y1 + int(ys.mean())
        else:
            cx, cy = x1 + w // 2, y1 + h // 2
        txt = str(seg["id"])
        tw = dr.textlength(txt, font=font) if font else 6 * len(txt)
        tx, ty = cx - tw / 2, cy - size / 2
        dr.rectangle([tx - 2, ty - 1, tx + tw + 2, ty + size + 1], fill="black")
        dr.text((tx, ty), txt, fill="yellow", font=font)
    ov.save(args.out, quality=90)
    print("wrote", args.out, len(d["segments"]), "segments")


if __name__ == "__main__":
    main()
