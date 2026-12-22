"""GPU step: run every prompt once at a low threshold and save raw segments.

raw/<prompt>/<image>.json.gz holds all detections before any dedup or class threshold, so prompts can
be re-thresholded and combined later on CPU. Resumable; adding a prompt only runs that prompt.
"""
import gzip
import json
import os
import re
import time

from PIL import Image

from .common import to_json
from .seg import detect
from .task import all_prompts


def slug(text):
    return re.sub(r"[^\w]+", "_", text.strip()).strip("_")


def raw_path(out, prompt, image_name):
    return os.path.join(out, "raw", slug(prompt), os.path.splitext(image_name)[0] + ".json.gz")


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write_gz(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path + ".tmp", "wt", compresslevel=5) as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def is_done(path, settings):
    """Done only if it was made with the same predict settings (tile size etc.)."""
    try:
        return read_gz(path)["predict"] == settings
    except (OSError, EOFError, ValueError, KeyError):
        return False


def predict(cfg, images, out, make_runner, budget_min=None, log=print):
    """make_runner() is only called when something is missing, so a cached run needs no model."""
    runner = None
    t0, done, cached, skipped = time.time(), 0, 0, []
    for path in images:
        name = os.path.basename(path)
        for prompt in all_prompts(cfg):
            dst = raw_path(out, prompt, name)
            if is_done(dst, cfg["predict"]):
                cached += 1
                continue
            if budget_min is not None and time.time() - t0 > budget_min * 60:
                skipped.append(f"{prompt}/{name}")
                continue
            runner = runner or make_runner()
            t = time.time()
            img = Image.open(path).convert("RGB")
            segs = detect(runner, img, prompt, cfg["predict"])
            write_gz(dst, {"image": name, "size": list(img.size), "prompt": prompt,
                           "predict": cfg["predict"], "segments": to_json(segs, prompt)})
            done += 1
            log({"image": name, "prompt": prompt, "raw": len(segs), "sec": round(time.time() - t, 1)})
    res = {"done": done, "cached": cached, "skipped_budget": skipped}
    if runner:
        res.update(forwards=runner.forwards, sec_per_forward=round(runner.forward_s / max(1, runner.forwards), 2),
                   model_load_s=round(runner.load_s, 1), peak_vram_gb=runner.peak_vram_gb())
        runner.close()
    return res
