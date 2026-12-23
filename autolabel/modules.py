"""Pluggable pipeline modules. A task switches them on by listing names under `modules:`.

Stages run in order find -> filter -> understand; inside a stage, in the order listed in the config.
Contract, the same for every module:
  apply(ctx, segs) -> segs     CPU, repeatable
    find        appends candidate segments (label, score, margin, source set)
    filter      calls drop(seg, reason) on segments; never removes them from the list
    understand  sets seg["label"] or seg["attributes"]; may also call drop()
  predict(cfg, images, out, stub, budget_min, log) -> dict     optional, slow (GPU), cached under <out>
    Runs in the same order as apply. A module may call run_until() to see the segments that reach it.
  problems(cfg) -> [str]       extra config checks, only when the module is on
To add one: subclass Module, set name and stage, decorate with @register.
"""
import copy
import os

import cv2
import numpy as np

from .common import inter_area, rle_decode

STAGES = ("find", "filter", "understand")
REGISTRY = {}


class NotComputed(FileNotFoundError):
    """A cached GPU result is missing for the current settings."""


class Module:
    name = stage = None
    changes_masks = True        # False: only adds attributes, so mask scoring can skip it

    def configured(self, cfg):
        """True when the task holds the settings this module needs."""
        return True

    def problems(self, cfg):
        return []

    def predict(self, cfg, images, out, stub=False, budget_min=None, log=print):
        return None

    def apply(self, ctx, segs):
        raise NotImplementedError


class Context:
    """What a module may read while processing one image."""

    def __init__(self, cfg, out, image_name):
        self.cfg, self.out, self.image_name = cfg, out, image_name
        self.size = None


def register(cls):
    if cls.stage not in STAGES or not cls.name:
        raise ValueError(f"{cls.__name__}: needs a name and a stage in {STAGES}")
    if cls.name in REGISTRY:
        raise ValueError(f"module '{cls.name}' is already registered")
    REGISTRY[cls.name] = cls()
    return cls


def enabled(cfg):
    return [REGISTRY[n] for st in STAGES for n in cfg["modules"][st]]


def masks_only(cfg):
    """The same task without modules that only add attributes: what mask scoring needs."""
    c = copy.deepcopy(cfg)
    c["modules"] = {st: [n for n in names if REGISTRY[n].changes_masks] for st, names in cfg["modules"].items()}
    return c


def run_until(cfg, out, image_name, stop=None):
    """Apply the enabled modules in order, stopping before `stop`. Returns (ctx, segments)."""
    ctx, segs = Context(cfg, out, image_name), []
    for m in enabled(cfg):
        if m.name == stop:
            break
        segs = m.apply(ctx, segs)
    return ctx, segs


def drop(seg, reason):
    seg["dropped_by"] = reason


def alive(segs):
    return [s for s in segs if "dropped_by" not in s]


def interior_point(mask):
    """(x, y, radius) of the point furthest from the mask border, in crop coordinates."""
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(x), int(y), float(d[y, x])


def same_region(a, b, iou):
    i = inter_area(a, b)
    return i > 0 and i / (a["area"] + b["area"] - i) > iou


def load_prompts(ctx, prompts):
    """{prompt: [segments with decoded masks]} at or above each prompt's threshold."""
    from .predict import raw_path, read_gz
    res = {}
    for prompt, thr in prompts.items():
        doc = read_gz(raw_path(ctx.out, prompt, ctx.image_name))
        ctx.size = doc["size"]
        res[prompt] = [{**s, "mask": rle_decode(s["rle"], *s["size"]), "source": prompt}
                       for s in doc["segments"] if s["score"] >= thr]
    return res


@register
class Sam3(Module):
    """SAM3 text prompts. Also runs the exclude prompts when the exclude module is on."""
    name, stage = "sam3", "find"

    def predict(self, cfg, images, out, stub=False, budget_min=None, log=print):
        from .predict import predict

        def make_runner():
            if stub:
                from .seg import StubRunner
                return StubRunner()
            from .seg import Sam3Runner
            return Sam3Runner(os.environ.get("AL_SAM3", "facebook/sam3"))
        return predict(cfg, images, out, make_runner, budget_min, log)

    def apply(self, ctx, segs):
        # With verify on, weaker detections come along too (margin < 0) for the model to judge.
        low = ctx.cfg["verify"]["candidate_score"] if "verify" in ctx.cfg["modules"]["understand"] else 1.0
        for cname, c in ctx.cfg["classes"].items():
            for prompt, found in load_prompts(ctx, {p: min(t, low) for p, t in c["prompts"].items()}).items():
                segs += [{**s, "label": cname, "margin": s["score"] - c["prompts"][prompt]} for s in found]
        return segs


@register
class Exclude(Module):
    """Drop segments that are the same region as something found by an exclude prompt."""
    name, stage = "exclude", "filter"

    def configured(self, cfg):
        return bool(cfg["exclude"]["prompts"])

    def apply(self, ctx, segs):
        ex = ctx.cfg["exclude"]
        # A prompt counts only when the image has one clear detection of it; then weaker ones count too.
        regions = [s for v in load_prompts(ctx, ex["prompts"]).values() for s in v
                   if max(x["score"] for x in v) >= ex["present_score"]]
        for s in alive(segs):
            if any(same_region(s, r, ex["iou"]) for r in regions):
                drop(s, self.name)
        return segs


def dedup(segs, ios, reason):
    kept = []
    for s in sorted(segs, key=lambda d: -d["score"]):
        if all(inter_area(s, k) / max(1, min(s["area"], k["area"])) <= ios for k in kept):
            kept.append(s)
        else:
            drop(s, reason)


@register
class Dedup(Module):
    """One segment per object, inside each class only, so objects of different classes may nest."""
    name, stage = "dedup", "filter"

    def apply(self, ctx, segs):
        for cname in ctx.cfg["classes"]:
            dedup([s for s in alive(segs) if s["label"] == cname], ctx.cfg["postprocess"]["dedup_ios"], self.name)
        return segs


def typical_area(areas, how="median"):
    """Reference size of an image. "median": the middle segment, so many small background goods pull it
    down. "covered": size of the segment holding the middle labelled pixel, set by what fills the picture."""
    if not areas:
        return 0.0
    if how == "median":
        return float(np.median(areas))
    if how != "covered":
        raise ValueError(f"size_ref must be 'median' or 'covered', got {how!r}")
    a = np.sort(np.asarray(areas, float))[::-1]
    return float(a[np.searchsorted(np.cumsum(a), a.sum() / 2)])


@register
class Shape(Module):
    """Drop tiny pieces and thin slivers."""
    name, stage = "shape", "filter"

    def apply(self, ctx, segs):
        p = ctx.cfg["postprocess"]
        for cname in ctx.cfg["classes"]:
            group = [s for s in alive(segs) if s["label"] == cname]
            big = [s for s in group if s["area"] >= p["min_area"]]
            med = typical_area([s["area"] for s in big], p.get("size_ref", "median"))
            for s in group:
                thin = s.get("min_thickness", p["min_thickness"])      # a find module may set its own limit
                if s["area"] < max(p["min_area"], p["min_area_rel"] * med) or (
                        thin and 2 * interior_point(s["mask"])[2] / np.sqrt(s["area"]) < thin):
                    drop(s, self.name)
        return segs


@register
class Exclusive(Module):
    """Classes in the same group cannot overlap: the higher score wins."""
    name, stage = "exclusive", "filter"

    def configured(self, cfg):
        return bool(cfg["postprocess"]["exclusive_classes"])

    def apply(self, ctx, segs):
        p = ctx.cfg["postprocess"]
        for group in p["exclusive_classes"]:
            dedup([s for s in alive(segs) if s["label"] in group], p["dedup_ios"], self.name)
        return segs


from . import naming, pf_rpn, verify  # noqa: E402,F401  (registers the modules)
