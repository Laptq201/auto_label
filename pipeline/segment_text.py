#!/usr/bin/env python3
"""segment_text.py - open-vocabulary segmentation of ANY image with SAM3 text prompt.

Output is segment data (COCO RLE + id + label), not boxes:
  <outdir>/segments.json
  <outdir>/segments_ids.jpg   masks tinted, ids centred on each mask

With --merge, mask fragments of the same object (SAM3 often returns 3-4 parts)
are grouped by IoU / IoM and unioned into one segment id.

Example:
  python segment_text.py photo.jpg --text "box" --merge --outdir out/vin0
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
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def inter_area(m1, b1, m2, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return int(np.logical_and(m1[iy1 - b1[1]:iy2 - b1[1], ix1 - b1[0]:ix2 - b1[0]],
                              m2[iy1 - b2[1]:iy2 - b2[1], ix1 - b2[0]:ix2 - b2[0]]).sum())


def merge_masks(kept, iou_thr, iom_thr):
    n = len(kept)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            inter = inter_area(kept[i]["mask"], kept[i]["bbox"], kept[j]["mask"], kept[j]["bbox"])
            if inter == 0:
                continue
            a, b = kept[i]["area"], kept[j]["area"]
            iou = inter / (a + b - inter)
            iom = inter / min(a, b)
            if iou > iou_thr or iom > iom_thr:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idxs in groups.values():
        x1 = min(kept[k]["bbox"][0] for k in idxs)
        y1 = min(kept[k]["bbox"][1] for k in idxs)
        x2 = max(kept[k]["bbox"][2] for k in idxs)
        y2 = max(kept[k]["bbox"][3] for k in idxs)
        canvas = np.zeros((y2 - y1, x2 - x1), dtype=bool)
        for k in idxs:
            bx1, by1, bx2, by2 = kept[k]["bbox"]
            canvas[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] |= kept[k]["mask"]
        out.append({"mask": canvas, "bbox": [x1, y1, x2, y2],
                    "score": max(kept[k]["score"] for k in idxs), "members": len(idxs)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--text", default="box")
    ap.add_argument("--model", default=os.environ.get("C2D_SAM3", "facebook/sam3"))
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=200)
    ap.add_argument("--merge", action="store_true", help="union mask fragments of the same object")
    ap.add_argument("--merge-iou", type=float, default=0.3)
    ap.add_argument("--merge-iom", type=float, default=0.6)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    proc = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model, dtype=dtype).to(dev).eval()
    inputs = proc(images=img, text=args.text, return_tensors="pt")
    inputs = {k: (v.to(dev, dtype) if v.is_floating_point() else v.to(dev)) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model(**inputs)
    r = proc.post_process_instance_segmentation(out, threshold=args.threshold,
                                               mask_threshold=args.mask_threshold,
                                               target_sizes=[(H, W)])[0]
    masks = r["masks"].cpu().numpy().astype(bool)
    scores = r["scores"].cpu().numpy()
    del model, out
    torch.cuda.empty_cache()

    kept = []
    for m, s in zip(masks, scores):
        area = int(m.sum())
        if area < args.min_area:
            continue
        bb = bbox_of(m)
        kept.append({"mask": m[bb[1]:bb[3], bb[0]:bb[2]], "bbox": list(bb), "area": area,
                     "score": float(s), "members": 1})
    print(f"{args.text}: {len(masks)} masks -> {len(kept)} kept", flush=True)
    if args.merge:
        kept = merge_masks(kept, args.merge_iou, args.merge_iom)
        print(f"merge: {len(kept)} segments", flush=True)

    segments = []
    for k in kept:
        x1, y1, x2, y2 = k["bbox"]
        crop = k["mask"]
        segments.append({"id": len(segments), "label": args.text, "score": round(k["score"], 4),
                         "members": k["members"],
                         "bbox": [x1, y1, x2, y2], "size": [int(y2 - y1), int(x2 - x1)],
                         "area": int(crop.sum()), "rle": rle_encode(crop)})
    json.dump({"image": args.image, "size": [W, H], "text": args.text, "merge": args.merge,
               "rle_note": "COCO-style RLE, column-major, on the bbox crop given by size",
               "n_segments": len(segments), "segments": segments},
              open(os.path.join(args.outdir, "segments.json"), "w"), indent=1)

    arr = np.array(img).astype(np.float32)
    rng = np.random.default_rng(0)
    for s in segments:
        h, w = s["size"]
        x1, y1, _, _ = s["bbox"]
        m = rle_decode(s["rle"], h, w)
        sub = arr[y1:y1 + h, x1:x1 + w]
        sub[m] = sub[m] * 0.5 + rng.integers(60, 255, 3) * 0.5
        arr[y1:y1 + h, x1:x1 + w] = sub
    ov = Image.fromarray(arr.astype(np.uint8))
    dr = ImageDraw.Draw(ov)
    size = max(14, int(H / 60))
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
    for s in segments:
        h, w = s["size"]
        x1, y1, _, _ = s["bbox"]
        txt = str(s["id"]) + (f" ({s['members']})" if s["members"] > 1 else "")
        tw = dr.textlength(txt, font=font) if font else 6 * len(txt)
        tx, ty = x1 + w / 2 - tw / 2, y1 + h / 2 - size / 2
        dr.rectangle([tx - 2, ty - 1, tx + tw + 2, ty + size + 1], fill="black")
        dr.text((tx, ty), txt, fill="yellow", font=font)
    ov.save(os.path.join(args.outdir, "segments_ids.jpg"), quality=92)
    print(f"wrote {len(segments)} segments -> {args.outdir}")


if __name__ == "__main__":
    main()
