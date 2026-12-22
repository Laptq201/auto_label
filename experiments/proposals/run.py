"""Class-agnostic proposals from PF-RPN or WeDetect-Uni on a folder of images (GPU).

Usage: run.py <pfrpn|wedetect-base|wedetect-large> <repo dir> <weights> <images dir> <out.json>
Output: {image: {"full": [[x1, y1, x2, y2, score], ...], "tiles": [...]}}, best first, at most 900 per view.
"""
import glob
import json
import os
import sys
import time

import cv2
import torch

kind, repo, weights, images, out = sys.argv[1:6]
sys.path.insert(0, repo)
TILE, OVERLAP, N = 768, 0.25, 900      # same tiling as the SAM3 step


def tiles(W, H):
    stride = int(TILE * (1 - OVERLAP))

    def starts(n):
        return [0] if n <= TILE else sorted({*range(0, n - TILE, stride), n - TILE})
    return [(x, y, min(W, x + TILE), min(H, y + TILE)) for y in starts(H) for x in starts(W)]


if kind == "pfrpn":
    from mmdet.apis import inference_detector, init_detector
    model = init_detector(os.path.join(repo, "configs/pf-rpn/pf-rpn_coco-imagenet.py"), weights, device="cuda:0")

    def infer(bgr):
        p = inference_detector(model, bgr).pred_instances
        return torch.cat([p.bboxes, p.scores[:, None]], 1).float().cpu()
else:
    import generate_proposal as gp
    from PIL import Image
    src = open(os.path.join(repo, "generate_proposal.py")).read()
    main = src[src.index("    # load detection model"):src.index("    with torch.no_grad():\n        outputs")]
    ns = {**vars(gp), "args": type("A", (), {"wedetect_uni_checkpoint": weights, "num_proposals": N})}
    exec("if True:\n" + main, ns)      # the repo only offers its loading code inside __main__
    model = ns["model"]

    def infer(bgr):
        r = model([Image.fromarray(bgr[:, :, ::-1])])[0]
        return torch.cat([r["bboxes"], r["scores"][:, None]], 1).float().cpu()

res, spent, calls = {}, 0.0, 0
with torch.no_grad():
    for f in sorted(glob.glob(os.path.join(images, "*.jpg"))):
        img = cv2.imread(f)
        H, W = img.shape[:2]
        t = time.time()
        full, cut = infer(img), []
        for x1, y1, x2, y2 in tiles(W, H):
            b = infer(img[y1:y2, x1:x2].copy()) + torch.tensor([x1, y1, x1, y1, 0.0])
            m = 3                      # drop boxes cut by a tile border that is not an image border
            bad = ((x1 > 0) & (b[:, 0] < x1 + m) | (y1 > 0) & (b[:, 1] < y1 + m)
                   | (x2 < W) & (b[:, 2] > x2 - m) | (y2 < H) & (b[:, 3] > y2 - m))
            cut.append(b[~bad])
            calls += 1
        spent, calls = spent + time.time() - t, calls + 1
        res[os.path.basename(f)] = {k: [[round(float(v), 4 if i == 4 else 1) for i, v in enumerate(r)] for r in b]
                                    for k, b in (("full", full), ("tiles", torch.cat(cut)))}
        print(os.path.basename(f), len(full), sum(map(len, cut)), flush=True)
json.dump(res, open(out, "w"))
print("DONE", kind, "sec/forward", round(spent / calls, 3), "VRAM GB",
      round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
