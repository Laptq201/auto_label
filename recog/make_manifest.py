#!/usr/bin/env python3
"""make_manifest.py - deterministic 24-instance manifest for the recognition PoC.

Strata (8 each):
  normal     large clean product segments from test_0
  small      the smallest segments from test_1/2/3
  ambiguous  4 unknown/multi-member segments + 4 Vinamilk cartons

Writes manifest.json and eval_sheet.csv (ground-truth columns left empty,
to be filled blind before looking at model output).

Example:
  python make_manifest.py --outdir /tmp/opencode/recog
"""
import argparse
import csv
import json
import os

SOURCES = [
    ("test_0.jpg", "/tmp/opencode/run12/img0/segments.json"),
    ("test_1.jpg", "/tmp/opencode/run12/img1/segments.json"),
    ("test_2.jpg", "/tmp/opencode/run12/img2/segments.json"),
    ("test_3.jpg", "/tmp/opencode/run12/img3/segments.json"),
    ("vin_0.jpg", "/tmp/opencode/vin/vin0/segments.json"),
    ("vin_1.jpg", "/tmp/opencode/vin/vin1/segments.json"),
]


def load():
    out = []
    for image, path in SOURCES:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        for s in d["segments"]:
            out.append({"image": image, "json": path, "seg_id": s["id"], "bbox": s["bbox"],
                        "area": s["area"], "label_in": s["label"], "score": s["score"],
                        "members": s.get("members", 1)})
    return out


def pick(cands, n, key):
    seen, out = set(), []
    for c in sorted(cands, key=key):
        k = (c["image"], c["seg_id"])
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    allc = load()

    by_img = {}
    for c in allc:
        by_img.setdefault(c["image"], []).append(c)

    # normal: clean single-object products from test_0, mid-large
    t0 = [c for c in by_img.get("test_0.jpg", [])
          if c["members"] == 1 and c["label_in"] in ("product", "box", "bottle", "can")]
    areas = sorted(c["area"] for c in t0)
    lo, hi = areas[int(0.5 * len(areas))], areas[int(0.9 * len(areas))]
    normal = pick([c for c in t0 if lo <= c["area"] <= hi], 8, key=lambda c: -c["area"])

    # small: smallest plausible segments from test_1/2/3
    small_pool = [c for c in allc if c["image"] in ("test_1.jpg", "test_2.jpg", "test_3.jpg")
                  and 1500 <= c["area"] <= 15000]
    small = pick(small_pool, 8, key=lambda c: c["area"])

    # ambiguous: unknown or multi-member, then cartons
    amb_pool = [c for c in allc if c["image"].startswith("test_")
                and (c["label_in"] == "unknown" or c["members"] > 1)]
    amb = pick(amb_pool, 4, key=lambda c: -c["members"] * 100000 - c["area"])
    cart = []
    for im in ("vin_0.jpg", "vin_1.jpg"):
        cart += pick([c for c in allc if c["image"] == im], 2, key=lambda c: -c["area"])
    ambiguous = amb + cart

    manifest = []
    for stratum, items in (("normal", normal), ("small", small), ("ambiguous", ambiguous)):
        for c in items:
            manifest.append({"id": len(manifest), "stratum": stratum,
                             "image": c["image"], "bbox": c["bbox"], "area": c["area"],
                             "label_in": c["label_in"], "members": c["members"],
                             "score": c["score"], "seg_id": c["seg_id"]})
    json.dump({"seed": args.seed, "n": len(manifest), "instances": manifest},
              open(os.path.join(args.outdir, "manifest.json"), "w"), indent=1)

    cols = ["id", "stratum", "image", "bbox", "gt_label", "gt_integrity",
            "vlx_decision", "vlx_label", "vlx_integrity", "vlx_latency_s",
            "qwen_decision", "qwen_label", "qwen_integrity", "qwen_latency_s",
            "qwen_hallucination", "notes"]
    with open(os.path.join(args.outdir, "eval_sheet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in manifest:
            w.writerow([m["id"], m["stratum"], m["image"], m["bbox"], "", ""] + [""] * (len(cols) - 6))

    from collections import Counter
    print("manifest", len(manifest), dict(Counter(m["stratum"] for m in manifest)))
    print("images", dict(Counter(m["image"] for m in manifest)))
    print("wrote", os.path.join(args.outdir, "manifest.json"), "and eval_sheet.csv")


if __name__ == "__main__":
    main()
