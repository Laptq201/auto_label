#!/usr/bin/env python3
"""Tạo bộ đánh giá COCO từ nhãn OBB (YOLO 4 góc chuẩn hoá) trong yolo_organized.

Nhãn này sinh tự động bằng SAM2.1 từ HBB (convert_config.json: sam_hbb2obb), không phải GT người gán.
Dùng để đo sơ bộ: mỗi nhãn OBB thành polygon pixel, mọi ảnh là split "test" (không dùng để chỉnh).

  python build_gt_obb.py --n 40 --seed 1 --out /home/jovyan/auto_label_eval/obb_val40
"""
import argparse
import json
import os
import random

from PIL import Image

SRC = "/home/jovyan/yolo/yolo_organized/val_obb_sam"


def polygon_area(p):
    xs, ys = p[0::2], p[1::2]
    return abs(sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    labels_root = os.path.join(SRC, "labels")
    pairs = []  # (folder, stem)
    for folder in sorted(os.listdir(labels_root)):
        fdir = os.path.join(labels_root, folder)
        if not os.path.isdir(fdir):
            continue
        for f in os.listdir(fdir):
            if not f.endswith(".txt") or os.path.getsize(os.path.join(fdir, f)) == 0:
                continue
            stem = f[:-4]
            img = os.path.join(SRC, "images", folder, stem + ".jpg")
            if os.path.exists(img):
                pairs.append((folder, stem))
    random.Random(a.seed).shuffle(pairs)
    chosen = pairs[: a.n]

    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    images, anns = [], []
    for k, (folder, stem) in enumerate(chosen, start=1):
        src = os.path.join(SRC, "images", folder, stem + ".jpg")
        name = f"{folder}__{stem}.jpg"
        dst = os.path.join(img_dir, name)
        if not os.path.lexists(dst):
            os.symlink(src, dst)
        W, H = Image.open(src).size
        images.append({"id": k, "file_name": name, "width": W, "height": H, "split": "test"})
        with open(os.path.join(labels_root, folder, stem + ".txt")) as f:
            for line in f:
                v = line.split()
                if len(v) != 9:
                    continue
                c = [float(x) for x in v[1:]]
                poly = [c[i] * (W if i % 2 == 0 else H) for i in range(8)]
                xs, ys = poly[0::2], poly[1::2]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 1,
                             "segmentation": [poly], "bbox": [x0, y0, x1 - x0, y1 - y0],
                             "area": polygon_area(poly), "iscrowd": 0})

    gt = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "product"}]}
    with open(os.path.join(a.out, "gt.json"), "w") as f:
        json.dump(gt, f)
    print(f"{len(images)} ảnh, {len(anns)} vật -> {a.out}/gt.json")


if __name__ == "__main__":
    main()
