"""CPU step: run the enabled modules on cached results and build the final segments of each image."""
import json
import os

from .common import to_json
from .modules import Context, alive, enabled, interior_point


def postprocess_image(cfg, out, image_name):
    ctx, segs = Context(cfg, out, image_name), []
    for m in enabled(cfg):
        segs = m.apply(ctx, segs)
    final = sorted(alive(segs), key=lambda s: (s["bbox"][1], s["bbox"][0]))
    rows = to_json(final, None)
    for i, (r, s) in enumerate(zip(rows, final), start=1):
        x, y, _ = interior_point(s["mask"])
        r.update(id=i, label=s["label"], source=s["source"], margin=round(s["margin"], 4),
                 center=[s["bbox"][0] + x, s["bbox"][1] + y])
        if s.get("attributes"):
            r["attributes"] = s["attributes"]
    dropped = [{"by": s["dropped_by"], "label": s["label"], "source": s["source"], "bbox": s["bbox"],
                "score": round(s["score"], 4)} for s in segs if "dropped_by" in s]
    removed = {}
    for d in dropped:
        removed[d["by"]] = removed.get(d["by"], 0) + 1
    return {"image": image_name, "size": ctx.size, "task": cfg["task"], "modules": cfg["modules"],
            "n_segments": len(rows), "removed": removed, "segments": rows, "dropped": dropped}


def postprocess(cfg, out, image_names):
    docs = {}
    dst = os.path.join(out, "final")
    os.makedirs(dst, exist_ok=True)
    for name in image_names:
        docs[name] = postprocess_image(cfg, out, name)
        with open(os.path.join(dst, os.path.splitext(name)[0] + ".json"), "w") as f:
            json.dump(docs[name], f)
    return docs


def review_order(docs):
    """Images most worth a human look first: share of segments barely above their threshold."""
    rows = []
    for name, d in docs.items():
        s = d["segments"]
        unsure = sum(x["margin"] < 0.1 for x in s) / max(1, len(s))
        rows.append({"image": name, "segments": len(s), "unsure_share": round(unsure, 3)})
    return sorted(rows, key=lambda r: (r["segments"] > 0, -r["unsure_share"]))
