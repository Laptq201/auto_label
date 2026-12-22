#!/usr/bin/env python3
"""shelf_bands.py - 1 shelf = 1 band, tilt-aware.

Bands are built from the (possibly tilted) shelf polylines: at every column the
boundaries are sorted by y, so crossing lines can never create negative bands.
If a band still holds too many products (a missing shelf line), projection
peaks inside that band are added and the bands are rebuilt.

Outputs:
  final_bands.json  product segments (with shelf_id) + shelf band segments (RLE)
  final_bands.jpg   bands tinted with B-ids, products with ids

Example:
  python shelf_bands.py --product-json tile_b/segments.json \
      --shelf-json shelf/shelf_segments.json --image shelf/test_0.jpg --outdir bands
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ----------------------------------------------------------------- RLE
def rle_encode(mask):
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


# ----------------------------------------------------------------- drawing
def font_for(img, factor=80):
    size = max(14, int(img.size[1] / factor))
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


# ----------------------------------------------------------------- lines
def line_y(line, xs):
    pts = line["points"]
    return np.interp(xs, [p[0] for p in pts], [p[1] for p in pts])


def projection_peaks(img, prominence=0.10, min_gap_frac=0.05):
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    g = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    dy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    prof = np.mean(dy, axis=1)
    prof = gaussian_filter1d(prof / (prof.max() + 1e-6), 3.0)
    min_gap = max(20, int(img.size[1] * min_gap_frac))
    peaks, _ = find_peaks(prof, distance=min_gap, prominence=prominence)
    return peaks, prof


def build_bands(lines, W, H, min_h):
    """Bands between sorted boundary polylines; guarantees positive height."""
    if len(lines) < 2:
        return []
    xs = np.arange(W)
    Y = np.stack([line_y(ln, xs) for ln in lines])          # n_lines x W
    Ysort = np.sort(Y, axis=0)
    mid = W // 2
    bands = []
    for k in range(len(lines) - 1):
        top, bot = Ysort[k], Ysort[k + 1]
        hmed = float(np.median(bot - top))
        if hmed < min_h:
            continue
        mask = np.zeros((H, W), dtype=bool)
        for x in range(W):
            a = int(np.clip(top[x], 0, H))
            b = int(np.clip(bot[x], 0, H))
            if b > a:
                mask[a:b, x] = True
        ys, xs_ = np.where(mask)
        if len(xs_) == 0:
            continue
        x1, y1, x2, y2 = int(xs_.min()), int(ys.min()), int(xs_.max()) + 1, int(ys.max()) + 1
        def nearest_line(yv):
            d = np.abs(Y[:, mid] - yv)
            return int(lines[int(np.argmin(d))]["id"])
        bands.append({"id": len(bands), "label": "shelf_band", "kind": "shelf_band",
                      "top_line": nearest_line(top[mid]), "bottom_line": nearest_line(bot[mid]),
                      "bbox": [x1, y1, x2, y2], "size": [int(y2 - y1), int(x2 - x1)],
                      "area": int(mask.sum()), "mask": mask,
                      "y_top_p50": int(np.median(top)), "y_bottom_p50": int(np.median(bot))})
    return bands


def assign_products(prod, bands, W):
    segments = []
    for s in prod["segments"]:
        x1, y1, x2, y2 = s["bbox"]
        h, w = s["size"]
        m = rle_decode(s["rle"], h, w)
        best, sid = 0, None
        for b in bands:
            bx1, by1, bx2, by2 = b["bbox"]
            ix1, iy1 = max(x1, bx1), max(y1, by1)
            ix2, iy2 = min(x2, bx2), min(y2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = int(np.logical_and(m[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1],
                                       b["mask"][iy1:iy2, ix1:ix2]).sum())
            if inter > best:
                best, sid = inter, b["id"]
        if sid is None and bands:
            cy = (y1 + y2) / 2
            sid = min(bands, key=lambda b: abs((b["y_top_p50"] + b["y_bottom_p50"]) / 2 - cy))["id"]
        segments.append({"id": len(segments), "kind": "product", "label": s["label"],
                         "score": s["score"], "bbox": s["bbox"], "size": s["size"],
                         "area": s["area"], "shelf_id": sid, "rle": s["rle"]})
    return segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--product-json", required=True)
    ap.add_argument("--shelf-json", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--min-band-height", type=int, default=60)
    ap.add_argument("--split-busy", action="store_true",
                    help="split bands holding too many products with projection lines")
    ap.add_argument("--split-factor", type=float, default=1.8)
    ap.add_argument("--add-projection", action="store_true",
                    help="add projection lines everywhere (debug / over-segmentation comparison)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    prod = json.load(open(args.product_json))
    shelf = json.load(open(args.shelf_json))
    img = Image.open(args.image).convert("RGB")
    W, H = img.size

    lines = sorted(shelf["segments"], key=lambda s: np.mean([p[1] for p in s["points"]]))

    if args.add_projection or args.split_busy:
        peaks, prof = projection_peaks(img)
        peaks = [int(y) for y in peaks]
    else:
        peaks = []

    if args.add_projection:
        mean_y = [np.mean([p[1] for p in ln["points"]]) for ln in lines]
        for y in peaks:
            if all(abs(y - m) > H * 0.02 for m in mean_y):
                lines.append({"id": 1000 + len(lines), "label": "shelf_proj",
                              "score": float(prof[y]), "points": [[0, y], [W - 1, y]]})
                mean_y.append(y)
        lines = sorted(lines, key=lambda s: np.mean([p[1] for p in s["points"]]))
        print(f"projection added globally: {len(lines) - len(shelf['segments'])} lines")

    bands = build_bands(lines, W, H, args.min_band_height)
    segments = assign_products(prod, bands, W)

    if args.split_busy and bands:
        counts = Counter(s["shelf_id"] for s in segments)
        nz = [c for c in counts.values() if c > 0]
        med = float(np.median(nz)) if nz else 0
        busy = [b for b in bands if counts.get(b["id"], 0) > args.split_factor * med]
        added = 0
        for b in busy:
            for y in peaks:
                if b["bbox"][1] + 5 < y < b["bbox"][3] - 5:
                    lines.append({"id": 2000 + added, "label": "shelf_proj_split",
                                  "score": float(prof[y]), "points": [[0, y], [W - 1, y]]})
                    added += 1
        if added:
            lines = sorted(lines, key=lambda s: np.mean([p[1] for p in s["points"]]))
            bands = build_bands(lines, W, H, args.min_band_height)
            segments = assign_products(prod, bands, W)
        print(f"split-busy: {len(busy)} busy bands, added {added} projection lines")

    shelf_out = []
    for b in bands:
        x1, y1, x2, y2 = b["bbox"]
        shelf_out.append({"id": len(segments) + len(shelf_out), "kind": "shelf_band",
                          "label": "shelf_band", "score": 1.0,
                          "top_line": b["top_line"], "bottom_line": b["bottom_line"],
                          "y_top_p50": b["y_top_p50"], "y_bottom_p50": b["y_bottom_p50"],
                          "bbox": b["bbox"], "size": b["size"], "area": b["area"],
                          "rle": rle_encode(b["mask"][y1:y2, x1:x2])})
    allseg = segments + shelf_out
    json.dump({"image": args.image, "size": [W, H],
               "rle_note": "COCO-style RLE, column-major, on the bbox crop given by size",
               "n_product": len(segments), "n_shelf_band": len(shelf_out),
               "segments": allseg}, open(os.path.join(args.outdir, "final_bands.json"), "w"), indent=1)

    counts = Counter(s["shelf_id"] for s in segments)
    print(f"bands: {len(bands)}  products: {len(segments)}")
    print("products per band:", dict(sorted(counts.items())))
    print(f"max products/band: {max(counts.values()) if counts else 0}")

    # overlay
    arr = np.array(img).astype(np.float32)
    band_cols = [(255, 80, 80), (80, 160, 255), (255, 220, 60), (80, 255, 160),
                 (255, 80, 255), (80, 255, 255), (255, 150, 80), (160, 80, 255)]
    for n, b in enumerate(bands):
        col = np.array(band_cols[n % len(band_cols)], dtype=np.float32)
        arr[b["mask"]] = arr[b["mask"]] * 0.82 + col * 0.18
    ov = Image.fromarray(arr.astype(np.uint8))
    dr = ImageDraw.Draw(ov)
    font, size = font_for(ov)
    for b in bands:
        label_at(dr, font, size, 60, (b["bbox"][1] + b["bbox"][3]) / 2, f"B{b['id']}", color="white")
    for s in segments:
        h, w = s["size"]
        x1, y1, _, _ = s["bbox"]
        m = rle_decode(s["rle"], h, w)
        ys, xs = np.where(m)
        if len(xs):
            label_at(dr, font, size, x1 + xs.mean(), y1 + ys.mean(), str(s["id"]))
    ov.save(os.path.join(args.outdir, "final_bands.jpg"), quality=92)
    print("wrote", os.path.join(args.outdir, "final_bands.json"))


if __name__ == "__main__":
    main()
