"""Box proposals from PF-RPN. Runs in its own Python 3.10 environment (old torch + mmcv), see colab/setup_pf_rpn.sh.

Usage: python -m autolabel.pf_rpn_worker job.json      (PYTHONPATH must contain the PF-RPN repo)
job: {"images": [[path, output json], ...], "predict": {...}, "repo": dir, "weights": file}
"""
import json
import os
import sys
import time

import cv2
import torch

from .seg import tile_grid, touches_inner_edge

TOP = 900


def main(job):
    from mmdet.apis import inference_detector, init_detector
    from torchvision.ops import nms
    p = job["predict"]
    model = init_detector(os.path.join(job["repo"], "configs/pf-rpn/pf-rpn_coco-imagenet.py"), job["weights"],
                          device="cuda:0")
    calls, spent = 0, 0.0
    for path, dst in job["images"]:
        img = cv2.imread(path)
        H, W = img.shape[:2]
        rows = []
        for k, tb in enumerate(tile_grid(W, H, p["tile"] or max(W, H), p["overlap"])):
            t = time.time()
            r = inference_detector(model, img[tb[1]:tb[3], tb[0]:tb[2]].copy()).pred_instances
            spent, calls = spent + time.time() - t, calls + 1
            for (x1, y1, x2, y2), s in zip(r.bboxes.tolist(), r.scores.tolist()):
                b = [x1 + tb[0], y1 + tb[1], x2 + tb[0], y2 + tb[1]]
                if not touches_inner_edge({"bbox": b}, tb, W, H, p["edge_margin"]):
                    rows.append([*b, s, k])
        t = torch.tensor(rows).reshape(-1, 6)
        t = t[nms(t[:, :4], t[:, 4], 0.7)[:TOP]]
        with open(dst + ".tmp", "w") as f:
            json.dump({"size": [W, H], "boxes": [[round(v, 4) for v in b] for b in t.tolist()]}, f)
        os.replace(dst + ".tmp", dst)
        print(os.path.basename(path), len(t), flush=True)
    print("PF_RPN_STATS", json.dumps({"sec_per_forward": round(spent / max(1, calls), 2), "forwards": calls,
                                      "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}))


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
