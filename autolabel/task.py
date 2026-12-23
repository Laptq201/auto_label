"""Task config: everything that changes between labelling tasks lives in one YAML file.

See tasks/_template.yaml for the documented fields.
"""
import copy
import re

import yaml

from .modules import REGISTRY

DEFAULTS = {
    "task": None,
    "classes": None,          # {name: {definition, prompts: {text: threshold}}}
    "modules": {"find": ["sam3"], "filter": ["dedup", "shape"], "understand": []},
    "exclude": {"prompts": {}, "iou": 0.5, "present_score": 0.0},
    "pf_rpn": {"label": None, "threshold": 0.9, "mask_score": 0.8, "min_box_iou": 0.5,
               "min_thickness": 0.2},
    "verify": {"model": "Qwen/Qwen3-VL-4B-Instruct", "labels": {}, "drop": [], "styles": ["dim"], "side": 384,
               "batch": 16, "candidate_score": 0.3, "accept": 0.5, "reject": 0.3},
    "naming": {"model": "tencent/WeMM-Ecom-4B", "prompt": "short", "subject": "retail product", "types": [],
               "same_item": 0.85, "reads_per_group": 2, "batch": 8, "side": 768, "margin": 0.06,
               "embed_model": "facebook/dinov2-base"},
    "predict": {"raw_threshold": 0.1, "mask_threshold": 0.5, "full_pass": True,
                "tile": 0, "overlap": 0.25, "edge_margin": 3},
    "postprocess": {"dedup_ios": 0.6, "min_area": 50, "min_area_rel": 0.0, "size_ref": "median", "min_thickness": 0.0,
                    "exclusive_classes": []},
    "gates": {"recall": [0.95, 0.85], "precision": [0.90, 0.80], "count_err": [0.05, 0.10],
              "dup_rate": [0.02, 0.05], "frag_merge_rate": [0.03, 0.08]},
    "eval": {"iou": 0.5, "max_dets": 300},
}
CLASS_KEYS = {"definition", "prompts"}


class TaskError(ValueError):
    pass


def parse_task(raw):
    errs = []
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in (raw or {}).items():
        if k not in DEFAULTS:
            errs.append(f"unknown key '{k}'")
        elif isinstance(DEFAULTS[k], dict):
            for kk, vv in (v or {}).items():
                if kk not in DEFAULTS[k]:
                    errs.append(f"unknown key '{k}.{kk}'")
                cfg[k][kk] = vv
        else:
            cfg[k] = v
    if not cfg["task"]:
        errs.append("'task' (name) is required")
    if not cfg["classes"]:
        errs.append("'classes' needs at least one class")
    lo = cfg["predict"]["raw_threshold"]
    prompts = [("exclude", p, t) for p, t in (cfg["exclude"]["prompts"] or {}).items()]
    for name, c in (cfg["classes"] or {}).items():
        c = c or {}
        for k in set(c) - CLASS_KEYS:
            errs.append(f"unknown key 'classes.{name}.{k}'")
        if not str(c.get("definition") or "").strip():
            errs.append(f"class '{name}': write a 'definition' (what counts as one object, what is left out)")
        if not c.get("prompts"):
            errs.append(f"class '{name}': needs at least one prompt")
        prompts += [(name, p, t) for p, t in (c.get("prompts") or {}).items()]
    for owner, p, t in prompts:
        if not isinstance(t, (int, float)) or not lo <= t <= 1:
            errs.append(f"{owner}: threshold of prompt '{p}' must be between raw_threshold ({lo}) and 1, got {t}")
    active = []
    for stage, names in cfg["modules"].items():
        for n in names or []:
            if n not in REGISTRY:
                errs.append(f"modules.{stage}: '{n}' does not exist. Available: {', '.join(sorted(REGISTRY))}")
            elif REGISTRY[n].stage != stage:
                errs.append(f"modules.{stage}: '{n}' belongs under '{REGISTRY[n].stage}'")
            elif not REGISTRY[n].configured(cfg):
                errs.append(f"modules.{stage}: '{n}' is on but its settings are empty")
            else:
                active.append(n)
        if len(set(names or [])) != len(names or []):
            errs.append(f"modules.{stage}: a module is listed twice")
        cfg["modules"][stage] = list(names or [])
    for n in active if not errs else []:
        errs += REGISTRY[n].problems(cfg)
    if not cfg["modules"]["find"]:
        errs.append("modules.find: needs at least one module")
    for g in cfg["postprocess"]["exclusive_classes"]:
        for name in g:
            if name not in (cfg["classes"] or {}):
                errs.append(f"exclusive_classes: unknown class '{name}'")
    seen = {}
    for _, p, _ in prompts:
        k = re.sub(r"[^\w]+", "_", str(p).strip()).strip("_")
        if not k or seen.setdefault(k, p) != p:
            errs.append(f"prompt '{p}' is empty or clashes with '{seen.get(k)}'")
    if errs:
        raise TaskError("invalid task config:\n  - " + "\n  - ".join(errs))
    return cfg


def idle_settings(cfg):
    """Modules that have settings in the task but are switched off."""
    on = {n for v in cfg["modules"].values() for n in v}
    return [n for n, m in REGISTRY.items() if n not in on and n != "sam3" and m.configured(cfg)]


def load_task(path):
    with open(path) as f:
        return parse_task(yaml.safe_load(f))


def all_prompts(cfg):
    """Every distinct prompt SAM3 must run, in config order. Exclude prompts cost GPU only when used."""
    out = [p for c in cfg["classes"].values() for p in c["prompts"]]
    if "exclude" in cfg["modules"]["filter"]:
        out += list(cfg["exclude"]["prompts"])
    return list(dict.fromkeys(out))
