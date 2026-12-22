"""Command line for any task config.

  python -m autolabel.pipeline check   tasks/x.yaml --images data/x [--gt gt.json]
  python -m autolabel.pipeline predict tasks/x.yaml --images data/x --out runs/x   # GPU, resumable
  python -m autolabel.pipeline label   tasks/x.yaml --images data/x --out runs/x [--gt gt.json]  # CPU
  python -m autolabel.pipeline tune    tasks/x.yaml --images data/x --out runs/x --gt gt.json    # CPU
  python -m autolabel.pipeline compare tasks/x.yaml --images data/x --out runs/x --gt gt.json    # CPU
  python -m autolabel.pipeline all     ...  # predict + label; prints RUN_DONE as the last line

--stub uses a fake model for CPU dry-runs. Images are *.jpg/*.jpeg/*.png in --images.
"""
import argparse
import copy
import json
import os
import sys
import time

from .score import evaluate, load_gt
from .modules import NotComputed, enabled, masks_only
from .task import TaskError, all_prompts, idle_settings, load_task


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


def cmd_check(cfg, images, gt):
    """Everything that can be verified before paying for a GPU."""
    from PIL import Image

    from .seg import tile_grid
    if not images:
        raise TaskError("no images found")
    stems = [os.path.splitext(os.path.basename(p))[0] for p in images]
    if len(set(stems)) != len(stems):
        raise TaskError("two images share the same name without extension")
    p, forwards = cfg["predict"], 0
    for path in images:
        with Image.open(path) as im:
            n = len(tile_grid(*im.size, p["tile"], p["overlap"])) if p["tile"] else 1
        forwards += 1 if n == 1 else n + bool(p["full_pass"])
    forwards *= len(all_prompts(cfg))
    print(f"OK task={cfg['task']} classes={list(cfg['classes'])} prompts={all_prompts(cfg)}")
    print("modules: " + " -> ".join(m.name for m in enabled(cfg)))
    for n in idle_settings(cfg):
        print(f"note: '{n}' has settings but is switched off")
    print(f"{len(images)} images, {forwards} SAM3 forwards, about {forwards * 1.33 / 60:.0f} min on a T4")
    if gt:
        names = {os.path.basename(x) for x in images}
        dev, test = splits(gt)
        found = sum(i["file_name"] in names for i in gt["images"])
        print(f"GT: {found}/{len(gt['images'])} images found, dev={len(dev)} test={len(test)}, "
              f"masks={'yes' if all(a.get('segmentation') for a in gt['annotations']) else 'NO (box only)'}")
        evaluate(cfg, {i["file_name"]: {"segments": []} for i in gt["images"]}, gt, with_ap=False)
    else:
        print("WARNING: no GT, so quality gates cannot be computed")


def splits(gt):
    """dev = images used for tuning, test = held out. Set "split" per GT image; default: test."""
    dev = {i["file_name"] for i in gt["images"] if i.get("split") == "dev"}
    return dev, {i["file_name"] for i in gt["images"]} - dev


def cmd_predict(cfg, images, out, a):
    def log(rec):
        with open(os.path.join(out, "progress.jsonl"), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    res = {}
    for m in enabled(cfg):
        r = m.predict(cfg, images, out, a.stub, a.budget_min, log)
        if r is not None:
            res[m.name] = r
    write_json(os.path.join(out, "predict.json"), res)
    return res


def cmd_label(cfg, images, out, gt):
    import csv

    import cv2

    from . import naming
    from .export_coco import to_coco
    from .post import postprocess, review_order
    from .render import draw
    docs = postprocess(cfg, out, [os.path.basename(p) for p in images])
    for p in images:
        name = os.path.basename(p)
        cv2.imwrite(os.path.join(out, "final", os.path.splitext(name)[0] + "_view.jpg"),
                    draw(cv2.imread(p), docs[name]))
    coco = to_coco(cfg, docs)
    write_json(os.path.join(out, "coco.json"), coco)
    named = naming.table(docs)
    for fname, rows in (("review.csv", review_order(docs)), ("names.csv", named)):
        if rows:
            with open(os.path.join(out, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    res = {"images": len(docs), "segments": sum(d["n_segments"] for d in docs.values()),
           "removed": {m.name: sum(d["removed"].get(m.name, 0) for d in docs.values())
                       for m in enabled(cfg) if m.stage != "find"}}
    labels = [s["label"] for d in docs.values() for s in d["segments"]]
    res["labels"] = {n: labels.count(n) for n in sorted(set(labels))}
    if named:
        res["naming"] = {"groups": len(named), "groups_to_review": sum(r["review"] for r in named),
                         "segments_with_brand": sum(r["count"] for r in named if r["brand"])}
    if gt:
        dev, test = splits(gt)
        res["scores"] = {k: evaluate(cfg, docs, gt, v) for k, v in (("dev", dev), ("test", test)) if v}
    return res


def cmd_tune(cfg, images, out, gt):
    """Pick each prompt's threshold by F1 on the dev split, then report dev and test."""
    from .post import postprocess_image
    cfg = masks_only(cfg)
    dev, test = splits(gt)
    if not dev:
        raise TaskError('tune needs GT images with "split": "dev"')
    names = [os.path.basename(p) for p in images]
    lo = cfg["predict"]["raw_threshold"]
    grid = [t for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8) if t >= lo]

    def run(c, split):
        docs = {n: postprocess_image(c, out, n) for n in names if n in split}
        return evaluate(c, docs, gt, split, with_ap=False)["classes"]

    def f1(m):
        return 2 * m["recall"] * m["precision"] / max(1e-9, m["recall"] + m["precision"])
    best = copy.deepcopy(cfg)
    if "verify" in cfg["modules"]["understand"]:
        # Prompt thresholds decide which masks the model was shown, so only accept / reject can move here.
        def total(m):
            return sum(f1(x) for x in m.values())
        cand = []
        for accept in (0.3, 0.5, 0.7, 0.9, 1.01):
            for reject in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
                best["verify"].update(accept=accept, reject=reject)
                cand.append((total(run(best, dev)), accept, reject))
        _, accept, reject = max(cand)
        best["verify"].update(accept=accept, reject=reject)
        return {"verify": {"accept": accept, "reject": reject}, "dev": run(best, dev),
                "test": run(best, test) if test else None}
    for cname, c in best["classes"].items():
        for prompt in list(c["prompts"]):
            scored = []
            for t in grid + [1.0]:                 # 1.0 = prompt switched off
                c["prompts"][prompt] = t
                scored.append((f1(run(best, dev)[cname]), -t))
            c["prompts"][prompt] = -max(scored)[1]
    return {"prompts": {n: c["prompts"] for n, c in best["classes"].items()},
            "dev": run(best, dev), "test": run(best, test) if test else None}


def unfinished(res):
    return any(r.get("skipped_budget") for r in (res.get("predict") or {}).values())


def next_actions(res):
    acts = []
    if unfinished(res):
        acts.append("Chưa chạy hết ảnh (hết ngân sách): chạy lại lệnh predict, phần đã xong được bỏ qua.")
    scores = (res.get("label") or {}).get("scores")
    if not scores:
        return acts + ["Chưa có GT: gán mask tay cho 10-20 ảnh rồi chạy lại label --gt, chưa nên dùng nhãn này."]
    split = "test" if "test" in scores else "dev"
    if scores[split]["iou_type"] == "box":
        acts.append("GT chỉ có box: độ khít của mask chưa được đo.")
    advice = {"recall": "bỏ sót vật: thêm prompt hoặc giảm tile (GPU), hoặc hạ ngưỡng (CPU)",
              "precision": "khoanh thừa: xem _view.jpg; thêm exclude, tăng ngưỡng hoặc lọc hình dạng",
              "count_err": "đếm lệch: sửa recall/precision trước",
              "dup_rate": "trùng: giảm dedup_ios (CPU)",
              "frag_merge_rate": "mảnh vụn/dính: tăng min_area_rel, min_thickness (CPU)"}
    for cname, m in scores[split]["classes"].items():
        bad = [k for k, v in m["gates"].items() if v != "PASS"]
        acts += [f"{cname}.{k} {m['gates'][k]} ({m[k]}): {advice.get(k, 'xem lại')}" for k in bad]
        if not bad:
            acts.append(f"{cname}: mọi cổng PASS trên {split}, có thể chạy cả bộ và duyệt theo review.csv.")
    return acts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "predict", "label", "tune", "compare", "all"])
    ap.add_argument("task")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out")
    ap.add_argument("--gt", help="COCO json; default: <images>/gt.json when it exists")
    ap.add_argument("--budget-min", type=float)
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    try:
        cfg = load_task(a.task)
        images = list_images(a.images)
        gt_path = a.gt or os.path.join(a.images, "gt.json")
        gt = load_gt(gt_path) if a.gt or os.path.exists(gt_path) else None
        if a.cmd == "check":
            return cmd_check(cfg, images, gt)
        if not a.out:
            ap.error("--out is required")
        if not images:
            raise TaskError("no images found")
        os.makedirs(a.out, exist_ok=True)
        if a.cmd == "tune":
            if not gt:
                raise TaskError("tune needs --gt")
            res = cmd_tune(cfg, images, a.out, gt)
            write_json(os.path.join(a.out, "tune.json"), res)
            print(json.dumps(res, ensure_ascii=False, indent=1))
            return
        if a.cmd == "compare":
            from .compare import compare, table
            if not gt:
                raise TaskError("compare needs --gt")
            dev, test = splits(gt)
            rows = compare(cfg, [os.path.basename(p) for p in images], a.out, gt, test or dev)
            write_json(os.path.join(a.out, "compare.json"), rows)
            print(f"split: {'test' if test else 'dev (no held-out images!)'}\n{table(rows)}")
            return
        ver = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION.json")
        res = {"task": cfg, "stub": a.stub, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "version": json.load(open(ver)) if os.path.exists(ver) else None}
        if a.cmd in ("predict", "all"):
            res["predict"] = cmd_predict(cfg, images, a.out, a)
        if a.cmd in ("label", "all") and not unfinished(res):
            res["label"] = cmd_label(cfg, images, a.out, gt)
        if a.cmd != "predict":
            res["next_actions"] = next_actions(res)
            write_json(os.path.join(a.out, "summary.json"), res)
            print(json.dumps({"label": res.get("label"), "next_actions": res["next_actions"]},
                             ensure_ascii=False, indent=1))
        print(f"RUN_DONE {cfg['task']}", flush=True)
    except (TaskError, NotComputed) as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
