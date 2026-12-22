"""SAM3 text-prompt runner (model loaded once), a CPU stub for dry-runs, and tiled inference."""
import time

import numpy as np

from .common import dedup_greedy, make_segment, merge_unionfind


class Sam3Runner:
    def __init__(self, model_path):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        t = time.time()
        self.proc = Sam3Processor.from_pretrained(model_path)
        self.model = Sam3Model.from_pretrained(model_path, dtype=self.dtype).to(self.dev).eval()
        self.load_s = time.time() - t
        self.forwards = 0
        self.forward_s = 0.0

    def __call__(self, img, prompt, threshold, mask_threshold=0.5, min_area=50):
        """img: PIL RGB. Returns segment dicts in img coordinates."""
        torch = self.torch
        W, H = img.size
        t = time.time()
        inputs = self.proc(images=img, text=prompt, return_tensors="pt")
        inputs = {k: (v.to(self.dev, self.dtype) if v.is_floating_point() else v.to(self.dev))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        r = self.proc.post_process_instance_segmentation(
            out, threshold=threshold, mask_threshold=mask_threshold, target_sizes=[(H, W)])[0]
        masks = r["masks"].cpu().numpy().astype(bool)
        scores = r["scores"].float().cpu().numpy()
        del out, r
        if self.dev == "cuda":
            torch.cuda.synchronize()
        self.forwards += 1
        self.forward_s += time.time() - t
        segs = []
        for m, s in zip(masks, scores):
            if m.sum() >= min_area:
                segs.append(make_segment(m, s))
        return segs

    def peak_vram_gb(self):
        if self.dev != "cuda":
            return 0.0
        return round(self.torch.cuda.max_memory_allocated() / 2**30, 2)


class StubRunner:
    """Fake detector for CPU dry-runs: returns a jittered grid of rectangles."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.load_s = 0.0
        self.forwards = 0
        self.forward_s = 0.0

    def __call__(self, img, prompt, threshold, mask_threshold=0.5, min_area=50):
        W, H = img.size
        self.forwards += 1
        segs = []
        step = max(40, min(W, H) // 6)
        for y in range(0, H - step + 1, step):
            for x in range(0, W - step + 1, step):
                s = float(self.rng.uniform(0.05, 0.95))
                if s < threshold:
                    continue
                m = np.zeros((H, W), dtype=bool)
                j = int(self.rng.integers(0, 6))
                m[y + 4 + j:y + step - 4, x + 4:x + step - 4 - j] = True
                segs.append(make_segment(m, s))
        return segs

    def peak_vram_gb(self):
        return 0.0


def tile_grid(W, H, tile, overlap):
    """Top-left corners of tiles of size tile (clipped) covering W x H with the given overlap ratio."""
    if W <= tile and H <= tile:
        return [(0, 0, W, H)]
    stride = max(1, int(tile * (1 - overlap)))

    def starts(n):
        if n <= tile:
            return [0]
        s = list(range(0, n - tile, stride))
        s.append(n - tile)
        return sorted(set(s))

    return [(x, y, min(W, x + tile), min(H, y + tile)) for y in starts(H) for x in starts(W)]


def touches_inner_edge(seg, tile_box, W, H, margin=3):
    """True when the segment touches a tile border that is not an image border (likely cut)."""
    x1, y1, x2, y2 = seg["bbox"]
    tx1, ty1, tx2, ty2 = tile_box
    return ((tx1 > 0 and x1 - tx1 < margin) or (ty1 > 0 and y1 - ty1 < margin)
            or (tx2 < W and tx2 - x2 < margin) or (ty2 < H and ty2 - y2 < margin))


def run_variant(runner, img, v):
    """Run one variant config on a PIL image. Returns (segments, n_raw)."""
    W, H = img.size
    raw = []
    if v.get("mode", "full") in ("full", "tiled"):
        raw += runner(img, v["prompt"], v["threshold"])
    if v.get("mode") == "tiled":
        for tb in tile_grid(W, H, v["tile"], v["overlap"]):
            if tb == (0, 0, W, H):
                continue
            for s in runner(img.crop(tb), v["prompt"], v["threshold"]):
                x1, y1, x2, y2 = s["bbox"]
                s["bbox"] = [x1 + tb[0], y1 + tb[1], x2 + tb[0], y2 + tb[1]]
                if not touches_inner_edge(s, tb, W, H):
                    raw.append(s)
    merge = v.get("merge", "none")
    if merge == "unionfind":
        segs = merge_unionfind(raw)
    elif merge == "greedy":
        segs = dedup_greedy(raw, v.get("ios", 0.6))
    else:
        segs = raw
    return segs, len(raw)
