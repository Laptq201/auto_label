#!/usr/bin/env python3
"""shelf_segment.py - segment shelf lines (not objects, not boxes).

SAM3 text-prompt masks for "shelf", filtered to long thin horizontal strips,
then each mask is reduced to a centreline polyline y(x). Lines are merged when
they describe the same shelf edge.

Outputs <outdir>/shelf_segments.json and <outdir>/shelf_lines.jpg.

Example:
  python shelf_segment.py /root/work/data/sku110k/data/test_0.jpg \
      --outdir /root/work/out/shelf --sam3-model /root/work/models/sam3
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import Sam3Model, Sam3Processor


def rle_encode(mask):
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    if flat.size == 0:
        return []
    p = np.concatenate([[0], np.flatnonzero(flat[1:] != flat[:-1]) + 1, [flat.size]])
    counts = np.diff(p)
    if flat[0] == 1:
        counts = np.concatenate([[0], counts])
    return [int(c) for c in counts]


def centreline(mask, mask_idx, step=12):
    """y(x) median row per column, sampled every `step` px, gaps > 40 px split."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    x0, x1 = xs.min(), xs.max()
    parts, cur, prev_x = [], [], None
    for x in range(x0, x1 + 1, step):
        col = ys[(xs >= x) & (xs < x + step)]
        if len(col) == 0:
            continue
        y = int(np.median(col))
        if prev_x is not None and x - prev_x > 40:
            if len(cur) >= 3:
                parts.append(cur)
            cur = []
        cur.append([int(x + step // 2), y])
        prev_x = x
    if len(cur) >= 3:
        parts.append(cur)
    return [{"points": p, "mask_idx": mask_idx} for p in parts]


def _merge_pass(lines, y_tol, x_overlap, x_gap):
    out = []
    for ln in sorted(lines, key=lambda l: -len(l["points"])):
        px = [p[0] for p in ln["points"]]
        py = np.mean([p[1] for p in ln["points"]])
        merged = False
        for m in out:
            mx = [p[0] for p in m["points"]]
            my = np.mean([p[1] for p in m["points"]])
            ov = max(0, min(max(px), max(mx)) - max(min(px), min(mx)))
            span = min(max(px) - min(px), max(mx) - min(mx)) + 1
            gap = max(0, max(min(px), min(mx)) - min(max(px), max(mx)))
            if abs(py - my) < y_tol and (ov / span > x_overlap or gap < x_gap):
                m["points"] = sorted(m["points"] + ln["points"])
                m["score"] = max(m["score"], ln["score"])
                m["members"] += 1
                m["mask_ids"] |= set(ln.get("mask_ids", {ln.get("mask_idx")}))
                merged = True
                break
        if not merged:
            out.append({"points": list(ln["points"]), "score": ln["score"], "members": 1,
                        "mask_ids": set(ln.get("mask_ids", {ln.get("mask_idx")}))})
    return out


def merge_lines(lines, y_tol=45, x_overlap=0.3, x_gap=200):
    """Merge greedily until stable: a line can become a neighbour only after it
    absorbs another fragment, so one pass is not enough."""
    while True:
        out = _merge_pass(lines, y_tol, x_overlap, x_gap)
        if len(out) == len(lines):
            break
        lines = out
    for m in out:
        by_x = {}
        for x, y in m["points"]:
            by_x.setdefault(x, []).append(y)
        m["points"] = [[x, int(np.median(v))] for x, v in sorted(by_x.items())]
    return sorted(out, key=lambda l: np.mean([p[1] for p in l["points"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--text", default="shelf")
    ap.add_argument("--sam3-model", default=os.environ.get("C2D_SAM3", "facebook/sam3"))
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--min-width-frac", type=float, default=0.2)
    ap.add_argument("--max-height-frac", type=float, default=0.12)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    proc = Sam3Processor.from_pretrained(args.sam3_model)
    model = Sam3Model.from_pretrained(args.sam3_model, dtype=dtype).to(dev).eval()
    inputs = proc(images=img, text=args.text, return_tensors="pt")
    inputs = {k: (v.to(dev, dtype) if v.is_floating_point() else v.to(dev)) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model(**inputs)
    r = proc.post_process_instance_segmentation(out, threshold=args.threshold,
                                               mask_threshold=args.mask_threshold,
                                               target_sizes=[(H, W)])[0]
    masks = r["masks"].cpu().numpy().astype(bool)
    scores = r["scores"].cpu().numpy()
    print(f"SAM3 '{args.text}': {len(masks)} masks", flush=True)
    del model, out
    torch.cuda.empty_cache()

    raw, kept = [], []
    for i, (m, s) in enumerate(zip(masks, scores)):
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        raw.append({"i": i, "score": float(s), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    "w": int(w), "h": int(h), "area": int(m.sum())})
        if w < args.min_width_frac * W or h > args.max_height_frac * H:
            continue
        for part in centreline(m, i):
            kept.append({"points": part["points"], "score": float(s), "mask_idx": part["mask_idx"]})
    lines = merge_lines(kept)
    for n, ln in enumerate(lines):
        ln["id"] = n
        ln["y_mean"] = int(np.mean([p[1] for p in ln["points"]]))
        ln["x_range"] = [ln["points"][0][0], ln["points"][-1][0]]
        ln["length"] = ln["x_range"][1] - ln["x_range"][0]
    print(f"masks: {len(raw)} -> thin strips: {sum(1 for r in raw if r['w'] >= args.min_width_frac * W and r['h'] <= args.max_height_frac * H)}"
          f" -> polyline parts: {len(kept)} -> merged shelf lines: {len(lines)}", flush=True)
    for ln in lines:
        print(f"  shelf {ln['id']}: y~{ln['y_mean']} x={ln['x_range']} len={ln['length']} score={ln['score']:.2f}")

    segments = []
    for ln in lines:
        union = np.zeros((H, W), dtype=bool)
        for k in ln["mask_ids"]:
            union |= masks[k]
        ys, xs = np.where(union)
        if len(xs) == 0:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        crop = union[y1:y2, x1:x2]
        segments.append({"id": ln["id"], "label": "shelf", "score": round(ln["score"], 4),
                         "bbox": [x1, y1, x2, y2], "size": [int(y2 - y1), int(x2 - x1)],
                         "area": int(crop.sum()), "mask_ids": sorted(ln["mask_ids"]),
                         "points": ln["points"], "rle": rle_encode(crop)})
    for ln in lines:
        ln["mask_ids"] = sorted(ln["mask_ids"])
    json.dump({"image": args.image, "size": [W, H], "text": args.text,
               "rle_note": "COCO-style RLE, column-major, on the bbox crop given by size",
               "raw_masks": raw, "lines": lines, "segments": segments},
              open(os.path.join(args.outdir, "shelf_segments.json"), "w"), indent=1)
    print(f"exported {len(segments)} shelf segments (mask RLE)", flush=True)

    ov = img.copy()
    dr = ImageDraw.Draw(ov)
    rng = np.random.default_rng(1)
    for ln in lines:
        col = tuple(int(c) for c in rng.integers(80, 255, 3))
        dr.line([tuple(p) for p in ln["points"]], fill=col, width=5)
        x, y = ln["points"][0]
        dr.text((x + 4, y - 22), f"L{ln['id']}", fill="yellow")
    ov.save(os.path.join(args.outdir, "shelf_lines.jpg"), quality=92)
    print("wrote", os.path.join(args.outdir, "shelf_lines.jpg"))


if __name__ == "__main__":
    main()
