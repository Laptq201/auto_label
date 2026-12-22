"""Measure each module and prompt by flipping it alone, on saved results (CPU, no GPU).

Rows: the task as configured, then one row per flip: "- x" switched off, "+ x" switched on.
d_found / d_lost count GT objects gained or lost against the configured task.
"""
import copy

from .modules import REGISTRY, masks_only
from .post import postprocess_image
from .score import evaluate

ORDER = ["exclude", "dedup", "shape", "exclusive"]      # where a switched-on filter is inserted


def variants(cfg):
    cfg = masks_only(cfg)
    yield "current", cfg
    on = cfg["modules"]["filter"]
    for name, m in REGISTRY.items():
        if not m.changes_masks or not m.configured(cfg) or cfg["modules"][m.stage] == [name] and m.stage == "find":
            continue
        if m.stage != "filter":
            c = copy.deepcopy(cfg)
            on_now = name in c["modules"][m.stage]
            (c["modules"][m.stage].remove if on_now else c["modules"][m.stage].append)(name)
            yield f"{'-' if on_now else '+'} {name}", c
            continue
        c = copy.deepcopy(cfg)
        if name in on:
            c["modules"]["filter"].remove(name)
            yield f"- {name}", c
        else:
            rank = {n: i for i, n in enumerate(ORDER)}
            pos = sum(rank.get(n, len(ORDER)) < rank.get(name, len(ORDER)) for n in on)
            c["modules"]["filter"].insert(pos, name)
            yield f"+ {name}", c
    for cname, cl in cfg["classes"].items():
        for p in cl["prompts"]:
            if len(cl["prompts"]) > 1:
                c = copy.deepcopy(cfg)
                del c["classes"][cname]["prompts"][p]
                yield f'- prompt "{p}" ({cname})', c


def compare(cfg, names, out, gt, split):
    rows, base = [], None
    for label, c in variants(cfg):
        try:
            docs = {n: postprocess_image(c, out, n) for n in names if n in split}
        except FileNotFoundError:
            rows.append({"variant": label, "skipped": "needs GPU results that were not computed"})
            continue
        res = evaluate(c, docs, gt, split, with_ap=False, with_matches=True)["classes"]
        found = {k: m.pop("matched_gt") for k, m in res.items()}
        base = base or found
        for k, m in res.items():
            rows.append({"variant": label, "class": k, "n_pred": m["n_pred"], "recall": m["recall"],
                         "precision": m["precision"], "count_err": m["count_err"],
                         "d_found": len(found[k] - base[k]), "d_lost": len(base[k] - found[k])})
    return rows


def table(rows):
    head = ["variant", "class", "n_pred", "recall", "precision", "count_err", "d_found", "d_lost"]
    body = [[str(r.get(h, "")) for h in head] if "skipped" not in r else [r["variant"], r["skipped"]] + [""] * 6
            for r in rows]
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head)] + body)
