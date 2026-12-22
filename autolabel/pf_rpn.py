"""Find module `pf_rpn`: objects that no text prompt describes.

PF-RPN proposes class-agnostic boxes tile by tile, then SAM3 turns each box into a mask on the same tile.
The result gets the class `pf_rpn.label`. It ranks below every SAM3 text detection, so it only fills gaps:
dedup keeps the text detection when both cover the same object.
"""
import json
import os
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from .common import make_segment, rle_decode, to_json
from .modules import Module, NotComputed, register

SCORE_LOW, SCORE_HIGH = 0.67, 1.26      # range of PF-RPN scores seen on 30 shelf images


def box_path(out, image_name):
    return os.path.join(out, "pf_rpn", "boxes", os.path.splitext(image_name)[0] + ".json")


def mask_path(out, image_name):
    return os.path.join(out, "pf_rpn", "masks", os.path.splitext(image_name)[0] + ".json.gz")


class BoxToMask:
    """SAM3 prompted with boxes."""

    def __init__(self, path, model=None, processor=None):
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.proc = processor or Sam3TrackerProcessor.from_pretrained(path)
        self.model = (model or Sam3TrackerModel.from_pretrained(path, dtype=self.dtype)).to(self.dev).eval()

    def __call__(self, img, boxes, batch=32):
        """PIL image, boxes in its coordinates -> list of (H, W) bool masks and their predicted IoU."""
        torch, masks, quality = self.torch, [], []
        first = self.proc(images=img, return_tensors="pt")
        with torch.inference_mode():
            emb = self.model.get_image_embeddings(first["pixel_values"].to(self.dev, self.dtype))
            for i in range(0, len(boxes), batch):
                b = self.proc(input_boxes=[[list(map(float, x)) for x in boxes[i:i + batch]]],
                              original_sizes=first["original_sizes"], return_tensors="pt")
                o = self.model(input_boxes=b["input_boxes"].to(self.dev, self.dtype), image_embeddings=emb,
                               multimask_output=False)
                m = self.proc.post_process_masks(o.pred_masks.float().cpu(), first["original_sizes"])[0]
                masks += list(m[:, 0].numpy().astype(bool))
                quality += o.iou_scores.float().cpu().reshape(-1).tolist()
        return masks, quality

    def close(self):
        import gc
        self.model = None
        gc.collect()
        if self.dev == "cuda":
            self.torch.cuda.empty_cache()


class StubBoxToMask:
    def __call__(self, img, boxes, batch=32):
        masks = []
        for x1, y1, x2, y2 in boxes:
            m = np.zeros((img.height, img.width), bool)
            m[int(y1):int(y2), int(x1):int(x2)] = True
            masks.append(m)
        return masks, [1.0] * len(boxes)

    def close(self):
        pass


def stub_boxes(W, H):
    return [[x, y, x + 40, y + 40, round(0.7 + 0.5 * ((x + y) % 7) / 7, 3), 0]
            for y in range(10, H - 45, 90) for x in range(10, W - 45, 90)]


def box_iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i, area = iw * ih, lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return i / (area(a) + area(b) - i)


@register
class PfRpn(Module):
    name, stage = "pf_rpn", "find"

    def configured(self, cfg):
        return bool(cfg["pf_rpn"]["label"])

    def problems(self, cfg):
        c, errs = cfg["pf_rpn"], []
        if c["label"] not in cfg["classes"]:
            errs.append(f"pf_rpn.label: '{c['label']}' is not a class of this task")
        if c["threshold"] < c["mask_score"]:
            errs.append("pf_rpn.threshold must be >= pf_rpn.mask_score: lower boxes get no mask")
        return errs

    def settings(self, cfg):
        return {"mask_score": cfg["pf_rpn"]["mask_score"],
                **{k: cfg["predict"][k] for k in ("tile", "overlap", "edge_margin")}}

    def propose(self, cfg, images, out, stub, log):
        os.makedirs(os.path.dirname(box_path(out, "x")), exist_ok=True)
        if stub:
            for p in images:
                W, H = Image.open(p).size
                with open(box_path(out, os.path.basename(p)), "w") as f:
                    json.dump({"size": [W, H], "boxes": stub_boxes(W, H)}, f)
            return {}
        env = {k: os.environ.get(k) for k in ("AL_PFRPN_PY", "AL_PFRPN_REPO", "AL_PFRPN_WEIGHTS")}
        missing = [k for k, v in env.items() if not v]
        if missing:
            raise RuntimeError(f"pf_rpn needs {', '.join(missing)}: run colab/setup_pf_rpn.sh first")
        job = {"images": [[os.path.abspath(p), os.path.abspath(box_path(out, os.path.basename(p)))] for p in images],
               "predict": cfg["predict"], "repo": env["AL_PFRPN_REPO"], "weights": env["AL_PFRPN_WEIGHTS"]}
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(job, f)
            f.flush()
            r = subprocess.run([env["AL_PFRPN_PY"], "-W", "ignore", "-m", "autolabel.pf_rpn_worker", f.name],
                               cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), text=True,
                               capture_output=True,
                               env={**os.environ, "PYTHONPATH": env["AL_PFRPN_REPO"], "MPLBACKEND": "agg"})
        if r.returncode:
            raise RuntimeError("PF-RPN failed:\n" + (r.stdout + r.stderr)[-3000:])
        stats = [x for x in r.stdout.splitlines() if x.startswith("PF_RPN_STATS ")]
        return json.loads(stats[-1].split(" ", 1)[1]) if stats else {}

    def predict(self, cfg, images, out, stub=False, budget_min=None, log=print):
        from .predict import is_done, write_gz
        from .seg import tile_grid
        want, p = self.settings(cfg), cfg["predict"]
        todo = [x for x in images if not is_done(mask_path(out, os.path.basename(x)), want)]
        res = {"done": 0, "cached": len(images) - len(todo), "skipped_budget": []}
        if not todo:
            return res
        t0 = time.time()
        res["proposals"] = self.propose(cfg, todo, out, stub, log)
        res["proposals_s"] = round(time.time() - t0, 1)
        sam, t1, n = StubBoxToMask() if stub else BoxToMask(os.environ.get("AL_SAM3", "facebook/sam3")), time.time(), 0
        for path in todo:
            name = os.path.basename(path)
            if budget_min is not None and time.time() - t0 > budget_min * 60:
                res["skipped_budget"].append(f"pf_rpn/{name}")
                continue
            img = Image.open(path).convert("RGB")
            with open(box_path(out, name)) as f:
                boxes = [b for b in json.load(f)["boxes"] if b[4] >= want["mask_score"]]
            rows = []
            for k, tb in enumerate(tile_grid(*img.size, p["tile"] or max(img.size), p["overlap"])):
                mine = [b for b in boxes if b[5] == k]
                if not mine:
                    continue
                local = [[b[0] - tb[0], b[1] - tb[1], b[2] - tb[0], b[3] - tb[1]] for b in mine]
                for b, m, q in zip(mine, *sam(img.crop(tb), local)):
                    s = make_segment(m, b[4], (tb[0], tb[1]))
                    if s:
                        rows.append({**to_json([s], "pf_rpn")[0], "box": b[:4], "mask_quality": round(q, 3)})
            write_gz(mask_path(out, name), {"image": name, "size": list(img.size), "predict": want, "segments": rows})
            res["done"], n = res["done"] + 1, n + len(boxes)
            log({"image": name, "pf_rpn_masks": len(rows)})
        sam.close()
        res.update(masks=n, masks_s=round(time.time() - t1, 1))
        return res

    def apply(self, ctx, segs):
        from .predict import read_gz
        c, path = ctx.cfg["pf_rpn"], mask_path(ctx.out, ctx.image_name)
        if not os.path.exists(path):
            raise NotComputed(f"{ctx.image_name}: no pf_rpn result, run predict")
        doc = read_gz(path)
        ctx.size = doc["size"]
        ceiling = min(t for cl in ctx.cfg["classes"].values() for t in cl["prompts"].values())
        for s in doc["segments"]:
            # A mask that does not fill its box means SAM3 picked something else inside or around it.
            if s["score"] < c["threshold"] or box_iou(s["bbox"], s["box"]) < c["min_box_iou"]:
                continue
            rank = min(1.0, max(0.0, (s["score"] - SCORE_LOW) / (SCORE_HIGH - SCORE_LOW)))
            segs.append({**s, "mask": rle_decode(s["rle"], *s["size"]), "source": "pf_rpn", "label": c["label"],
                         "score": 0.99 * ceiling * rank, "margin": s["score"] - c["threshold"], "min_thickness": c["min_thickness"],
                         "attributes": {"pf_rpn_score": s["score"]}})
        return segs
