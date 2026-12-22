"""Understand module `naming`: a vision-language model reads brand, product name and type of every segment.

Look-alike segments of one image are grouped first (image embedding, complete linkage), only the clearest
`reads_per_group` of each group are read, and the whole group gets the answer. When the reads of a group
name different brands, the brand stays empty and the group is marked for review.
Embeddings and answers are cached per segment in <out>/naming/, so `same_item` and `reads_per_group` can be
changed on CPU as long as the segments they pick were read. The module never adds or drops a segment.
"""
import gc
import hashlib
import json
import os
import re
import time
import unicodedata

import cv2
import numpy as np

from .modules import Module, NotComputed, alive, register, run_until
from .verify import seg_key

FIELDS = ("brand", "name", "type")
EXAMPLES = ("norvita", "haldena")       # made-up brands of the prompts below; never a valid answer
# Wording measured in reports/naming2_ket_qua.md. Better one per model: short for WeMM-Ecom-4B, read_first for Qwen3-VL-4B.
PROMPTS = {
    "short": (
        'The picture shows one {subject} cut from a shelf photo. Read only the main product in the middle.\n'
        'Answer with one JSON object with the keys brand, name and type. Copy brand and name exactly as printed. '
        'When the text is blurred, too small or hidden, use null: a wrong brand is worse than null.\n'
        'type is exactly one of {types}.\n\nExamples of answers for other pictures:\n'
        'Clear label: {{"brand": "Norvita", "name": "Oat Drink Vanilla", "type": "{a}"}}\n'
        'Only the brand is readable: {{"brand": "Haldena", "name": null, "type": "{b}"}}\n'
        'No readable text: {{"brand": null, "name": null, "type": "{c}"}}'),
    "read_first": (
        'The picture shows one {subject} cut from a shelf photo. Look only at the main product in the middle.\n'
        'Answer with one JSON object with these keys, in this order:\n'
        'text: the words you can actually read on the product, at most 12 words, or "" when nothing is readable.\n'
        'brand: the brand, only if it appears in text; otherwise null.\n'
        'name: the product name or variant, only if it appears in text; otherwise null.\n'
        'type: exactly one of {types}.\n\nExamples of answers for other pictures:\n'
        '{{"text": "Norvita Oat Drink Vanilla 1L", "brand": "Norvita", "name": "Oat Drink Vanilla", "type": "{a}"}}\n'
        '{{"text": "", "brand": null, "name": null, "type": "{c}"}}'),
}


def prompt_text(n):
    t = n["types"]
    return PROMPTS[n["prompt"]].format(subject=n["subject"], types=", ".join(t), a=t[0], b=t[min(3, len(t) - 1)], c=t[-1])


def norm(v):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", str(v)).lower())


def clean(text, types):
    """Model output -> {brand, name, type}, None where nothing usable was said."""
    try:
        d = json.loads(re.search(r"\{.*?\}", text, re.S).group(0))
    except (AttributeError, ValueError):
        d = {}
    res = {}
    for k in FIELDS:
        v = d.get(k) if isinstance(d, dict) else None
        v = v.strip() if isinstance(v, str) else None
        bad = not v or norm(v) in ("", "null", "none", "unknown", "na", "unreadable") or any(e in norm(v) for e in EXAMPLES)
        res[k] = None if bad or norm(v).startswith("thebrandprinted") else v
    if res["type"] not in types:
        res["type"] = None
    return res


def same_text(a, b):
    a, b = norm(a), norm(b)
    return a == b or min(len(a), len(b)) >= 3 and (a in b or b in a)


def merge(reads):
    """Answers of one group, clearest segment first -> (fields, review)."""
    brands = [r["brand"] for r in reads if r["brand"]]
    conflict = any(not same_text(brands[0], b) for b in brands[1:])
    out = {k: next((r[k] for r in reads if r[k]), None) for k in FIELDS}
    if conflict:
        out["brand"] = out["name"] = None
    elif out["brand"]:                  # the name must come from a read that saw the brand, if there is one
        out["name"] = next((r["name"] for r in reads if r["brand"] and r["name"]), out["name"])
    return out, conflict or not out["brand"]


def crop(img_rgb, seg, margin):
    x1, y1, x2, y2 = seg["bbox"]
    p = int(margin * max(x2 - x1, y2 - y1))
    return img_rgb[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p]


def groups_of(segs, emb, same_item):
    """Lists of indices. Every pair inside a group is at least `same_item` similar and has the same class."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    res = []
    for label in sorted({s["label"] for s in segs}):
        idx = [i for i, s in enumerate(segs) if s["label"] == label]
        if len(idx) == 1 or same_item > 1:
            res += [[i] for i in idx]
            continue
        v = np.stack([emb[seg_key(segs[i])] for i in idx]).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        d = np.clip(1 - v @ v.T, 0, 2)
        np.fill_diagonal(d, 0)
        lab = fcluster(linkage(squareform((d + d.T) / 2, checks=False), "complete"), 1 - same_item, "distance")
        res += [[i for i, k in zip(idx, lab) if k == g] for g in np.unique(lab)]
    for g in res:
        g.sort(key=lambda i: (-segs[i]["area"], i))         # clearest (largest) first
    return sorted(res, key=lambda g: (segs[g[0]]["bbox"][1], segs[g[0]]["bbox"][0]))


def _id(*parts):
    return hashlib.md5(json.dumps(parts).encode()).hexdigest()[:10]


def emb_path(cfg, out, image_name):
    n = cfg["naming"]
    return os.path.join(out, "naming", "emb_" + _id(n["embed_model"], n["margin"]), os.path.splitext(image_name)[0] + ".npz")


def read_path(cfg, out, image_name):
    n = cfg["naming"]
    return os.path.join(out, "naming", "read_" + _id(n["model"], prompt_text(n), n["margin"], n["side"]),
                        os.path.splitext(image_name)[0] + ".json.gz")


def load_emb(path):
    if not os.path.exists(path):
        return {}
    with np.load(path) as z:
        return dict(zip(z["keys"].tolist(), z["vecs"]))


def save_emb(path, emb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, keys=np.array(list(emb)), vecs=np.stack(list(emb.values())).astype(np.float16))
    os.replace(path + ".tmp", path)


class Embedder:
    def __init__(self, repo):
        import torch
        from transformers import AutoModel
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(repo, dtype=torch.float32).to(self.dev).eval()

    def __call__(self, crops, batch=64):
        torch, out = self.torch, []
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        for i in range(0, len(crops), batch):
            ims = np.stack([letterbox(c, 224) for c in crops[i:i + batch]])
            x = torch.from_numpy(ims).to(self.dev).permute(0, 3, 1, 2).float() / 255
            with torch.inference_mode():
                out.append(self.model(pixel_values=(x - mean) / std).last_hidden_state[:, 0].cpu().numpy())
        return np.concatenate(out)


def letterbox(im, side):
    h, w = im.shape[:2]
    s = side / max(h, w)
    h, w = max(1, round(h * s)), max(1, round(w * s))
    out = np.full((side, side, 3), 127, np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return out


class Reader:
    """Greedy, no thinking, fp16: the settings of the comparison in reports/naming2_ket_qua.md."""

    def __init__(self, repo):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(repo)
        self.proc.tokenizer.padding_side = "left"
        dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(repo, dtype=dtype, device_map=self.dev).eval()

    def __call__(self, crops, text, side):
        from PIL import Image
        torch, chat = self.torch, []
        for c in crops:
            im, s = Image.fromarray(c), side / max(c.shape[:2])
            im = im.resize((max(32, round(im.width * s)), max(32, round(im.height * s))), Image.BICUBIC)
            chat.append([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}])
        x = self.proc.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                          padding=True, return_dict=True, return_tensors="pt").to(self.dev)
        with torch.inference_mode():
            y = self.model.generate(**x, max_new_tokens=200, do_sample=False)
        return self.proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)


class StubEmbedder:
    def __init__(self, repo=None):
        pass

    def __call__(self, crops):
        return np.stack([np.append(c.reshape(-1, 3).mean(0), 1.0) for c in crops])


class StubReader(StubEmbedder):
    def __call__(self, crops, text, side):
        return ['{"brand": "Stub", "name": null, "type": "x"}'] * len(crops)


@register
class Naming(Module):
    name, stage, changes_masks = "naming", "understand", False

    def configured(self, cfg):
        return bool(cfg["naming"]["types"])

    def problems(self, cfg):
        n, errs = cfg["naming"], []
        if n["prompt"] not in PROMPTS:
            errs.append(f"naming.prompt: use one of {', '.join(PROMPTS)}")
        if not 0 < n["same_item"] <= 1.01:
            errs.append("naming.same_item must be between 0 and 1 (1.01 = read every segment)")
        if n["reads_per_group"] < 1 or n["batch"] < 1:
            errs.append("naming.reads_per_group and naming.batch must be at least 1")
        return errs

    def predict(self, cfg, images, out, stub=False, budget_min=None, log=print):
        from .predict import read_gz, write_gz
        n, t0 = cfg["naming"], time.time()
        jobs, emb_s = [], 0.0
        embedder = None
        for path in images:                                          # all embeddings first, then one reader
            name = os.path.basename(path)
            segs = alive(run_until(cfg, out, name, self.name)[1])
            dst = emb_path(cfg, out, name)
            emb = load_emb(dst)
            todo = [s for s in segs if seg_key(s) not in emb]
            if todo:
                embedder = embedder or (StubEmbedder if stub else Embedder)(n["embed_model"])
                t, img = time.time(), cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
                emb.update(zip(map(seg_key, todo), embedder([crop(img, s, n["margin"]) for s in todo])))
                save_emb(dst, emb)
                emb_s += time.time() - t
            groups = groups_of(segs, emb, n["same_item"])
            jobs.append((path, segs, [segs[i] for g in groups for i in g[:n["reads_per_group"]]], len(groups)))
        embedder = None
        gc.collect()
        reader, read, cached, spent, skipped = None, 0, 0, 0.0, []
        for path, segs, reps, _ in jobs:
            name = os.path.basename(path)
            dst = read_path(cfg, out, name)
            have = read_gz(dst) if os.path.exists(dst) else {}
            todo = [s for s in reps if seg_key(s) not in have]
            cached += len(reps) - len(todo)
            if not todo:
                continue
            if budget_min is not None and time.time() - t0 > budget_min * 60:
                skipped.append(name)
                continue
            reader = reader or (StubReader if stub else Reader)(n["model"])
            t, img = time.time(), cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            # Similar shapes together: less padding inside a batch.
            todo.sort(key=lambda s: (s["bbox"][3] - s["bbox"][1]) / (s["bbox"][2] - s["bbox"][0]))
            for i in range(0, len(todo), n["batch"]):
                part = todo[i:i + n["batch"]]
                answers = reader([crop(img, s, n["margin"]) for s in part], prompt_text(n), n["side"])
                have.update(zip(map(seg_key, part), answers))
            write_gz(dst, have)
            read += len(todo)
            spent += time.time() - t
            log({"image": name, "naming": len(todo), "segments": len(segs), "sec": round(time.time() - t, 1)})
        return {"segments": sum(len(j[1]) for j in jobs), "groups": sum(j[3] for j in jobs), "read": read, "cached": cached,
                "skipped_budget": skipped, "embed_s": round(emb_s, 1), "sec_per_read": round(spent / max(1, read), 2)}

    def apply(self, ctx, segs):
        from .predict import read_gz
        n, live = ctx.cfg["naming"], alive(segs)
        emb, path = load_emb(emb_path(ctx.cfg, ctx.out, ctx.image_name)), read_path(ctx.cfg, ctx.out, ctx.image_name)
        reads = read_gz(path) if os.path.exists(path) else {}
        missing = NotComputed(f"{ctx.image_name}: some segments were never read for naming, run predict")
        if any(seg_key(s) not in emb for s in live):
            raise missing
        for gid, g in enumerate(groups_of(live, emb, n["same_item"]), start=1):
            reps = [seg_key(live[i]) for i in g[:n["reads_per_group"]]]
            if any(k not in reads for k in reps):
                raise missing
            fields, review = merge([clean(reads[k], n["types"]) for k in reps])
            for i in g:
                live[i]["attributes"] = {**live[i].get("attributes", {}), **fields, "group": gid, "review": review}
        return segs


def table(docs):
    """One row per group, groups to check first."""
    rows = []
    for name, d in docs.items():
        by = {}
        for s in d["segments"]:
            if "group" in s.get("attributes", {}):
                by.setdefault(s["attributes"]["group"], []).append(s)
        for gid, ss in by.items():
            a = ss[0]["attributes"]
            rows.append({"image": name, "group": gid, "count": len(ss), "review": int(a["review"]),
                         **{k: a[k] or "" for k in FIELDS}, "segment_ids": " ".join(str(s["id"]) for s in ss)})
    return sorted(rows, key=lambda r: (-r["review"], r["image"], r["group"]))
