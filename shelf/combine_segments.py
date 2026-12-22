#!/usr/bin/env python3
"""combine_segments.py - final pipeline output = segment data (product + shelf).

Merges the product segments (run10 segments.json, COCO RLE) and the shelf
segments (shelf_segment.py shelf_segments.json) into one id space and writes:
  final_segments.json  every segment: id, label, kind, score, bbox, size, area, rle
  final_segments.jpg   product masks with ids + shelf polylines with S-ids

Example:
  python combine_segments.py --product-json tile_b/segments.json \
      --shelf-json shelf/shelf_segments.json --image shelf/test_0.jpg \
      --outdir final
"""
import argparse
import json
import os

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


def font_for(img, size_factor=80):
    size = max(14, int(img.size[1] / size_factor))
    font = None
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/home/lapquang/anaconda3/fonts/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(fp, size)
            break
        except OSError:
            continue
    if font is None and hasattr(ImageFont, "load_default"):
        font = ImageFont.load_default(size=size)
    return font, size


def label_at(dr, font, size, x, y, txt, color="yellow"):
    tw = dr.textlength(txt, font=font) if font else 6 * len(txt)
    tx, ty = x - tw / 2, y - size / 2
    dr.rectangle([tx - 2, ty - 1, tx + tw + 2, ty + size + 1], fill="black")
    dr.text((tx, ty), txt, fill=color, font=font)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--product-json", required=True)
    ap.add_argument("--shelf-json", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    prod = json.load(open(args.product_json))
    shelf = json.load(open(args.shelf_json))
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    assert [W, H] == list(prod["size"]), f"image {W,H} != product json {prod['size']}"
    assert [W, H] == list(shelf["size"]), f"image {W,H} != shelf json {shelf['size']}"

    segments = []
    for s in prod["segments"]:
        segments.append({"id": len(segments), "kind": "product", "label": s["label"],
                         "score": s["score"], "bbox": s["bbox"], "size": s["size"],
                         "area": s["area"], "tiles": s.get("tiles"), "members": s.get("members", 1),
                         "rle": s["rle"]})
    for s in shelf["segments"]:
        segments.append({"id": len(segments), "kind": "shelf", "label": "shelf",
                         "score": s["score"], "bbox": s["bbox"], "size": s["size"],
                         "area": s["area"], "points": s["points"], "rle": s["rle"]})

    out = {"image": args.image, "size": [W, H],
           "rle_note": "COCO-style RLE, column-major, on the bbox crop given by size",
           "n_product": sum(1 for s in segments if s["kind"] == "product"),
           "n_shelf": sum(1 for s in segments if s["kind"] == "shelf"),
           "segments": segments}
    json.dump(out, open(os.path.join(args.outdir, "final_segments.json"), "w"), indent=1)

    # overlay: product masks + ids, shelf lines + S-ids
    arr = np.array(img).astype(np.float32)
    rng = np.random.default_rng(0)
    for s in segments:
        if s["kind"] != "product":
            continue
        h, w = s["size"]
        x1, y1, _, _ = s["bbox"]
        m = rle_decode(s["rle"], h, w)
        sub = arr[y1:y1 + h, x1:x1 + w]
        sub[m] = sub[m] * 0.5 + rng.integers(60, 255, 3) * 0.5
        arr[y1:y1 + h, x1:x1 + w] = sub
    ov = Image.fromarray(arr.astype(np.uint8))
    dr = ImageDraw.Draw(ov)
    font, size = font_for(ov)
    for s in segments:
        if s["kind"] == "product":
            h, w = s["size"]
            x1, y1, _, _ = s["bbox"]
            m = rle_decode(s["rle"], h, w)
            ys, xs = np.where(m)
            if len(xs):
                label_at(dr, font, size, x1 + xs.mean(), y1 + ys.mean(), str(s["id"]))
        else:
            dr.line([tuple(p) for p in s["points"]], fill=(0, 255, 255), width=5)
            x, y = s["points"][0]
            label_at(dr, font, size, x + 40, y - 25, f"S{s['id']}", color="cyan")
    ov.save(os.path.join(args.outdir, "final_segments.jpg"), quality=92)
    print(f"final segments: {len(segments)} ({out['n_product']} product + {out['n_shelf']} shelf) -> {args.outdir}")


if __name__ == "__main__":
    main()
