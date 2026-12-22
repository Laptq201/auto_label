"""Combine saved segments of several prompts, each with its own score threshold (CPU only).

  python -m autolabel.ensemble runs/pilot1/seg --parts V2_tiled_product:0.6 V3_tiled_box:0.4 \
      --out runs/pilot1/seg/E1_product_box
"""
import argparse
import glob
import json
import os

from .common import dedup_greedy, rle_decode, to_json


def combine(parts, ios=0.6):
    """parts: [(segments doc, threshold)] of one image. Returns one deduplicated doc."""
    segs = []
    for doc, thr in parts:
        for s in doc["segments"]:
            if s["score"] >= thr:
                segs.append({**s, "mask": rle_decode(s["rle"], *s["size"])})
    out = to_json(dedup_greedy(segs, ios), "product")
    base = parts[0][0]
    return {"image": base["image"], "size": base["size"], "n_segments": len(out), "segments": out,
            "variant": {"ensemble": [[d["variant"]["name"], t] for d, t in parts], "ios": ios}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg_root")
    ap.add_argument("--parts", nargs="+", required=True, help="variant:threshold")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = [(p.rsplit(":", 1)[0], float(p.rsplit(":", 1)[1])) for p in a.parts]
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.seg_root, parts[0][0], "*.json"))):
        name = os.path.basename(f)
        docs = [(json.load(open(os.path.join(a.seg_root, v, name))), t) for v, t in parts]
        json.dump(combine(docs), open(os.path.join(a.out, name), "w"))


if __name__ == "__main__":
    main()
