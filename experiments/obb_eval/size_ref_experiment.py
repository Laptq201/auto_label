#!/usr/bin/env python3
"""Thử cỡ tham chiếu của bước shape trên raw đã cache (CPU, không chạy SAM3).

Chọn cấu hình theo F1 trên dev (20 ảnh), báo cáo test (20 ảnh) để kiểm tra lại.
"""
import json
import os
import sys

sys.path.insert(0, "/home/jovyan/auto_label")
from autolabel.modules import masks_only  # noqa: E402
from autolabel.pipeline import splits  # noqa: E402
from autolabel.post import postprocess_image  # noqa: E402
from autolabel.score import evaluate  # noqa: E402
from autolabel.task import load_task  # noqa: E402

RAW = "/home/jovyan/auto_label_eval/runs/my_shelf_obb40"
GT = "/home/jovyan/auto_label_eval/obb_val40/gt_split.json"
cfg0 = masks_only(load_task("/home/jovyan/auto_label/tasks/my_shelf.yaml"))
gt = json.load(open(GT))
dev, test = splits(gt)
names = sorted(i["file_name"] for i in gt["images"])

VARIANTS = [("covered", r, None) for r in (0.0, 0.2, 0.3, 0.4, 0.5)]
VARIANTS += [("median", r, None) for r in (0.2, 0.3, 0.4, 0.5)]
for ref in (0.7, 0.8, 0.9):
    VARIANTS += [("scored", r, ref) for r in (0.2, 0.3, 0.4, 0.5)]


def metrics(m):
    f1 = 2 * m["recall"] * m["precision"] / max(1e-9, m["recall"] + m["precision"])
    return {k: m[k] for k in ("n_gt", "n_pred", "recall", "precision", "count_err", "frag_merge_rate")} | {"f1": round(f1, 4)}


rows = []
for ref, r, rs in VARIANTS:
    c = json.loads(json.dumps(cfg0))
    c["postprocess"]["size_ref"] = ref
    c["postprocess"]["min_area_rel"] = r
    if rs is not None:
        c["postprocess"]["ref_score"] = rs
    docs = {n: postprocess_image(c, RAW, n) for n in names}
    d = metrics(evaluate(c, docs, gt, dev, with_ap=False)["classes"]["product"])
    t = metrics(evaluate(c, docs, gt, test, with_ap=False)["classes"]["product"])
    label = f"{ref} r={r}" + (f" ref_score={rs}" if rs is not None else "")
    rows.append((label, d, t))
    print(f"{label:28s} DEV f1={d['f1']:.3f} R={d['recall']:.3f} P={d['precision']:.3f} "
          f"cnt={d['count_err']:.3f} n_pred={d['n_pred']} | TEST f1={t['f1']:.3f} R={t['recall']:.3f} "
          f"P={t['precision']:.3f} cnt={t['count_err']:.3f} n_pred={t['n_pred']}", flush=True)

best = max(rows, key=lambda x: x[1]["f1"])
print("\nCHON TREN DEV:", best[0], "f1_dev=", best[1]["f1"])
print("TEST cua cau hinh da chon:", best[2])
json.dump([{"config": a, "dev": b, "test": c} for a, b, c in rows], open(
    "/home/jovyan/auto_label_eval/size_ref_results.json", "w"), indent=1)
