"""Understand module `verify`: a vision-language model names every segment from a fixed list of labels.

The model answers one multiple-choice question per segment. The probability of each option letter is
read from a single forward pass (no text generation), so every answer has a usable confidence.
Answers are cached per segment in <out>/verify/, so accept / reject can be changed on CPU.

Segments between `candidate_score` and their prompt's threshold are "tentative": they are only loaded
when this module is on, and only survive if the model accepts them.
"""
import gc
import hashlib
import json
import os
import string
import time

import cv2
import numpy as np

from .modules import Module, NotComputed, alive, drop, register, run_until

QUESTION = ("This photo shows store shelves or a similar scene. One region is marked with a red outline. "
            "What is inside the red outline?\n{options}\nAnswer with only the letter.")
STYLES = ("dim", "outline")


def question(cfg):
    labels = cfg["verify"]["labels"]
    return QUESTION.format(options="\n".join(f"{c}. {d}" for c, d in zip(string.ascii_uppercase, labels.values())))


def settings_id(cfg, style):
    v = cfg["verify"]
    return hashlib.md5(json.dumps([v["model"], question(cfg), style, v["side"]]).encode()).hexdigest()[:10]


def seg_key(s):
    x1, y1, x2, y2 = s["bbox"]
    h = hashlib.md5(np.packbits(s["mask"]).tobytes()).hexdigest()[:12]
    return f"{x1}_{y1}_{x2}_{y2}_{h}"


def cache_path(cfg, out, style, image_name):
    return os.path.join(out, "verify", settings_id(cfg, style), os.path.splitext(image_name)[0] + ".json.gz")


def view(img_rgb, seg, style, side, margin=0.35):
    """Square picture of one segment with some context. dim: surroundings darkened; outline: untouched."""
    H, W = img_rgb.shape[:2]
    x1, y1, x2, y2 = seg["bbox"]
    size = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    size = int(max(size, 48))
    ox, oy = int((x1 + x2 - size) / 2), int((y1 + y2 - size) / 2)
    out = np.full((size, size, 3), 127, np.uint8)
    mask = np.zeros((size, size), np.uint8)
    sx1, sy1, sx2, sy2 = max(0, ox), max(0, oy), min(W, ox + size), min(H, oy + size)
    out[sy1 - oy:sy2 - oy, sx1 - ox:sx2 - ox] = img_rgb[sy1:sy2, sx1:sx2]
    # Image borders can cut the square, never the mask itself: margin > 0 and the mask is inside the image.
    mask[y1 - oy:y2 - oy, x1 - ox:x2 - ox] = seg["mask"]
    out = cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA if size > side else cv2.INTER_CUBIC)
    mask = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST)
    if style == "dim":
        out[mask == 0] = (out[mask == 0] * 0.45).astype(np.uint8)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 0, 0), 2)
    return out


class QwenRunner:
    def __init__(self, path, model=None, processor=None):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        t = time.time()
        self.proc = processor or AutoProcessor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"      # the answer is read at the last position
        dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = model or Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=dtype, attn_implementation="sdpa", device_map=self.dev)
        self.model = self.model.to(self.dev).eval()
        if self.dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.load_s = time.time() - t

    def __call__(self, images, text, n_options):
        """List of RGB arrays -> array (len(images), n_options) of option probabilities."""
        from PIL import Image
        torch = self.torch
        chat = [[{"role": "user", "content": [{"type": "image", "image": Image.fromarray(im)},
                                              {"type": "text", "text": text}]}] for im in images]
        inputs = self.proc.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, padding=True,
                                               return_dict=True, return_tensors="pt").to(self.dev)
        ids = [self.proc.tokenizer.encode(c, add_special_tokens=False) for c in string.ascii_uppercase[:n_options]]
        assert all(len(i) == 1 for i in ids), "option letters must be single tokens"
        for _ in range(2):
            with torch.inference_mode():
                logits = self.model(**inputs.to(self.model.dtype), logits_to_keep=1).logits[:, -1].float()
            if torch.isfinite(logits).all():
                return logits[:, [i[0] for i in ids]].softmax(-1).cpu().numpy()
            print("non-finite logits in", self.model.dtype, "-> retrying in bfloat16", flush=True)
            self.model = self.model.to(torch.bfloat16)
        raise RuntimeError("model returns non-finite logits")

    def peak_vram_gb(self):
        return round(self.torch.cuda.max_memory_allocated() / 2**30, 2) if self.dev == "cuda" else 0.0

    def close(self):
        self.model = None
        gc.collect()
        if self.dev == "cuda":
            self.torch.cuda.empty_cache()


class StubVlm:
    load_s = 0.0

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def __call__(self, images, text, n):
        return self.rng.dirichlet([3] + [1] * (n - 1), len(images))

    def peak_vram_gb(self):
        return 0.0

    def close(self):
        pass


@register
class Verify(Module):
    name, stage = "verify", "understand"

    def configured(self, cfg):
        return bool(cfg["verify"]["labels"])

    def problems(self, cfg):
        v, errs = cfg["verify"], []
        errs += [f"verify.labels: missing class '{c}'" for c in cfg["classes"] if c not in v["labels"]]
        errs += [f"verify.drop: '{d}' is not in verify.labels" for d in v["drop"] if d not in v["labels"]]
        errs += [f"verify.drop: '{d}' is a class of this task" for d in v["drop"] if d in cfg["classes"]]
        errs += [f"verify.styles: unknown '{s}', use {STYLES}" for s in v["styles"] if s not in STYLES]
        if not v["styles"]:
            errs.append("verify.styles: needs at least one")
        if not cfg["predict"]["raw_threshold"] <= v["candidate_score"] <= 1:
            errs.append("verify.candidate_score must be between predict.raw_threshold and 1")
        return errs

    def predict(self, cfg, images, out, stub=False, budget_min=None, log=print):
        from .predict import read_gz, write_gz
        v, runner = cfg["verify"], None
        t0, asked, spent, cached, skipped = time.time(), 0, 0.0, 0, []
        text, labels = question(cfg), list(v["labels"])
        for path in images:
            name = os.path.basename(path)
            segs = alive(run_until(cfg, out, name, self.name)[1])
            for style in v["styles"]:
                dst = cache_path(cfg, out, style, name)
                have = read_gz(dst)["answers"] if os.path.exists(dst) else {}
                todo = [s for s in segs if seg_key(s) not in have]
                cached += len(segs) - len(todo)
                if not todo:
                    if not os.path.exists(dst):
                        write_gz(dst, {"labels": labels, "answers": have})
                    continue
                if budget_min is not None and time.time() - t0 > budget_min * 60:
                    skipped.append(f"{style}/{name}")
                    continue
                if runner is None:
                    runner = StubVlm() if stub else QwenRunner(os.environ.get("AL_QWEN", v["model"]))
                img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                t = time.time()
                for i in range(0, len(todo), v["batch"]):
                    part = todo[i:i + v["batch"]]
                    probs = runner([view(img, s, style, v["side"]) for s in part], text, len(labels))
                    for s, p in zip(part, probs):
                        have[seg_key(s)] = [round(float(x), 4) for x in p]
                write_gz(dst, {"labels": labels, "answers": have})
                asked += len(todo)
                spent += time.time() - t
                log({"image": name, "verify": style, "segments": len(todo), "sec": round(time.time() - t, 1)})
        res = {"asked": asked, "cached": cached, "skipped_budget": skipped,
               "ms_per_segment": round(1000 * spent / max(1, asked), 1)}
        if runner:
            res.update(model_load_s=round(runner.load_s, 1), peak_vram_gb=runner.peak_vram_gb())
            runner.close()
        return res

    def apply(self, ctx, segs):
        from .predict import read_gz
        v = ctx.cfg["verify"]
        labels, answers = list(v["labels"]), []
        for style in v["styles"]:
            path = cache_path(ctx.cfg, ctx.out, style, ctx.image_name)
            if not os.path.exists(path):
                raise NotComputed(f"{ctx.image_name}: no '{style}' answers, run predict")
            answers.append(read_gz(path)["answers"])
        for s in alive(segs):
            k = seg_key(s)
            if any(k not in a for a in answers):
                raise NotComputed(f"{ctx.image_name}: some segments were never shown to the model, run predict")
            p = np.mean([a[k] for a in answers], axis=0)
            mine, top = float(p[labels.index(s["label"])]), int(np.argmax(p))
            s["attributes"] = {**s.get("attributes", {}), "verify": {"answer": labels[top], "p": round(float(p[top]), 3),
                                                                      "p_class": round(mine, 3)}}
            tentative = s["margin"] < 0
            if mine >= (v["accept"] if tentative else v["reject"]):
                continue
            other = max((l for l in labels if l != s["label"]), key=lambda l: p[labels.index(l)])
            if other in v["drop"] or tentative and p[labels.index(other)] < v["accept"]:
                drop(s, self.name)
            else:
                s["label"] = other
        return segs
