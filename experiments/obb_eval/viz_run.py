#!/usr/bin/env python3
"""Vẽ GT và dự đoán my_shelf lên ảnh để xem lỗi.

Xanh lá: GT được khớp. Vàng: GT bị bỏ sót (FN). Đỏ mờ: dự đoán đúng (TP). Hồng: dự đoán thừa (FP).
Khớp theo IoU mask >= 0,5, tham lam theo IoU.
"""
import json
import os
import sys

import cv2
import numpy as np
from pycocotools import mask as mu

E = "/home/jovyan/auto_label_eval"
RUN = f"{E}/runs/my_shelf_obb40/coco.json"
GT = f"{E}/obb_val40/gt_split.json"
IMG_DIR = f"{E}/obb_val40/images"
OUT = f"{E}/viz"
os.makedirs(OUT, exist_ok=True)


def gt_mask(a, H, W):
    rles = mu.frPyObjects(a["segmentation"], H, W)
    return mu.decode(mu.merge(rles)).astype(bool)


def pred_mask(a, H, W):
    seg = a["segmentation"]
    if isinstance(seg, list):
        return mu.decode(mu.merge(mu.frPyObjects(seg, H, W))).astype(bool)
    return mu.decode(seg).astype(bool)


def draw(name, which=None):
    run = json.load(open(RUN))
    gt = json.load(open(GT))
    im = next(i for i in gt["images"] if i["file_name"] == name)
    H, W = im["height"], im["width"]
    img = cv2.imread(os.path.join(IMG_DIR, name))
    gts = [a for a in gt["annotations"] if a["image_id"] == im["id"]]
    preds = [a for a in run["annotations"] if a["image_id"] == run_img_id(run, name)]
    gm = [gt_mask(a, H, W) for a in gts]
    pm = [pred_mask(a, H, W) for a in preds]

    # IoU matrix and greedy matching
    iou = np.zeros((len(pm), len(gm)))
    for i, p in enumerate(pm):
        for j, g in enumerate(gm):
            inter = np.logical_and(p, g).sum()
            if inter:
                iou[i, j] = inter / np.logical_or(p, g).sum()
    matched_g, matched_p = set(), set()
    for i, j in sorted(((i, j) for i in range(len(pm)) for j in range(len(gm)) if iou[i, j] >= 0.5),
                       key=lambda t: -iou[t]):
        if i in matched_p or j in matched_g:
            continue
        matched_p.add(i)
        matched_g.add(j)

    canvas = img.copy()
    overlay = canvas.copy()
    for i, p in enumerate(pm):
        col = (255, 0, 0) if i in matched_p else (255, 0, 255)  # BGR: xanh dương = TP, tím = FP
        overlay[p] = col
    canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    for j, g in enumerate(gm):
        cnts, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = (0, 255, 0) if j in matched_g else (0, 255, 255)  # xanh lá = GT khớp, vàng = FN
        cv2.drawContours(canvas, cnts, -1, col, 3 if j not in matched_g else 2)
    n_tp, n_fp, n_fn = len(matched_p), len(pm) - len(matched_p), len(gm) - len(matched_g)
    txt = f"GT {len(gm)}  pred {len(pm)}  TP {n_tp}  FP {n_fp}  FN {n_fn}"
    cv2.rectangle(canvas, (0, 0), (min(W, 900), 46), (0, 0, 0), -1)
    cv2.putText(canvas, txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    out = os.path.join(OUT, f"{os.path.splitext(name)[0][:60]}.jpg")
    cv2.imwrite(out, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out, txt)
    return out


def run_img_id(run, name):
    return next(i["id"] for i in run["images"] if i["file_name"] == name)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        draw(n)
