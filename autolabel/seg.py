"""SAM3 text-prompt runner (model loaded once), a CPU stub for dry-runs, and tiled inference."""
import time

import numpy as np

from .common import make_segment


def iter_mask_chunks(proc, out, threshold, mask_threshold, size, max_pixels=100_000_000):
    """Yield (masks, scores) a few queries at a time, masks at full size as bool.

    Only one chunk is alive at a time. The caller turns each chunk into cropped segments before asking for
    the next one. Gathering every full-size mask first needs 1 byte per pixel per mask in RAM: 3.5k masks on
    a 24 Mpx photo is about 85 GB and killed the process. GPU memory is bounded the same way."""
    from types import SimpleNamespace
    n = max(1, int(max_pixels // (size[0] * size[1])))
    score = out.pred_logits.sigmoid()
    if out.presence_logits is not None:
        score = score * out.presence_logits.sigmoid()
    keep = (score[0] > threshold).nonzero()[:, 0]
    for k in range(0, len(keep), n):
        q = keep[k:k + n]
        part = SimpleNamespace(pred_logits=out.pred_logits[:, q], pred_boxes=out.pred_boxes[:, q],
                               pred_masks=out.pred_masks[:, q], presence_logits=out.presence_logits)
        r = proc.post_process_instance_segmentation(part, threshold=threshold, mask_threshold=mask_threshold,
                                                    target_sizes=[size])[0]
        yield r["masks"].cpu().numpy().astype(bool), r["scores"].float().cpu().numpy()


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

    def __call__(self, img, prompt, threshold, mask_threshold=0.5, min_area=20):
        """img: PIL RGB. Returns segment dicts in img coordinates."""
        torch = self.torch
        W, H = img.size
        t = time.time()
        inputs = self.proc(images=img, text=prompt, return_tensors="pt")
        inputs = {k: (v.to(self.dev, self.dtype) if v.is_floating_point() else v.to(self.dev))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        segs = []
        for masks, scores in iter_mask_chunks(self.proc, out, threshold, mask_threshold, (H, W)):
            for m, s in zip(masks, scores):
                if m.sum() >= min_area:
                    segs.append(make_segment(m, s))
            del masks
        del out
        if self.dev == "cuda":
            torch.cuda.synchronize()
        self.forwards += 1
        self.forward_s += time.time() - t
        return segs

    def peak_vram_gb(self):
        if self.dev != "cuda":
            return 0.0
        return round(self.torch.cuda.max_memory_allocated() / 2**30, 2)

    def close(self):
        """Free the GPU for the next model."""
        import gc
        self.model = None
        gc.collect()
        if self.dev == "cuda":
            self.torch.cuda.empty_cache()


class StubRunner:
    """Fake detector for CPU dry-runs: returns a jittered grid of rectangles."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.load_s = 0.0
        self.forwards = 0
        self.forward_s = 0.0

    def __call__(self, img, prompt, threshold, mask_threshold=0.5, min_area=20):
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

    def close(self):
        pass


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


def detect(runner, img, prompt, p):
    """All raw detections of one prompt: optional full-image pass plus tiles. No dedup."""
    W, H = img.size
    thr, mthr = p["raw_threshold"], p["mask_threshold"]
    tiles = tile_grid(W, H, p["tile"], p["overlap"]) if p["tile"] else []
    if len(tiles) == 1:
        tiles = []
    raw = list(runner(img, prompt, thr, mask_threshold=mthr)) if p["full_pass"] or not tiles else []
    for tb in tiles:
        for s in runner(img.crop(tb), prompt, thr, mask_threshold=mthr):
            x1, y1, x2, y2 = s["bbox"]
            s["bbox"] = [x1 + tb[0], y1 + tb[1], x2 + tb[0], y2 + tb[1]]
            if not touches_inner_edge(s, tb, W, H, p["edge_margin"]):
                raw.append(s)
    return raw
