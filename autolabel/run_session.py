"""One-command session driver: segmentation variants -> eval gates -> COCO export -> summary.json.

  python -m autolabel.run_session jobs/pilot.json --out runs/pilot [--stub]

Resumable: a (variant, image) result file that exists is skipped. Each stage catches its own
errors into ERROR_<stage>.txt so later stages still run. Last line printed: RUN_DONE <run_id>.
"""
import argparse
import glob
import json
import os
import time
import traceback

import numpy as np
from PIL import Image

from . import evalseg
from .common import to_json
from .seg import StubRunner, run_variant


def log(out, rec):
    rec["t"] = round(time.time(), 1)
    with open(os.path.join(out, "progress.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def stage(out, name, fn, summary):
    t = time.time()
    try:
        summary["stages"][name] = {"status": "ok", "result": fn()}
    except Exception:
        err = traceback.format_exc()
        open(os.path.join(out, f"ERROR_{name}.txt"), "w").write(err)
        summary["stages"][name] = {"status": "error", "error": err.strip().splitlines()[-1]}
        print(err, flush=True)
    summary["stages"][name]["sec"] = round(time.time() - t, 1)
    write_json(os.path.join(out, "summary.json"), summary)


def segment_stage(job, out, runner, images):
    t0 = time.time()
    budget = job.get("budget_min_seg", 60) * 60
    done, skipped = 0, []
    for v in job["variants"]:
        vdir = os.path.join(out, "seg", v["name"])
        os.makedirs(vdir, exist_ok=True)
        for path in images:
            name = os.path.basename(path)
            dst = os.path.join(vdir, os.path.splitext(name)[0] + ".json")
            if os.path.exists(dst):
                continue
            if time.time() - t0 > budget:
                skipped.append(f"{v['name']}/{name}")
                continue
            img = Image.open(path).convert("RGB")
            t = time.time()
            f0 = runner.forwards
            segs, n_raw = run_variant(runner, img, v)
            write_json(dst, {"image": name, "size": list(img.size), "variant": v, "n_raw": n_raw,
                             "n_segments": len(segs), "segments": to_json(segs, v["prompt"])})
            done += 1
            log(out, {"stage": "seg", "variant": v["name"], "image": name, "n_raw": n_raw,
                      "n_seg": len(segs), "forwards": runner.forwards - f0, "sec": round(time.time() - t, 1)})
    return {"done": done, "skipped_budget": skipped, "model_load_s": round(runner.load_s, 1),
            "forwards": runner.forwards,
            "sec_per_forward": round(runner.forward_s / max(1, runner.forwards), 2),
            "peak_vram_gb": runner.peak_vram_gb()}


def load_variant_docs(out, vname):
    docs = {}
    for f in sorted(glob.glob(os.path.join(out, "seg", vname, "*.json"))):
        d = json.load(open(f))
        docs[d["image"]] = d
    return docs


def eval_stage(job, out, gts):
    res = {}
    for v in job["variants"]:
        docs = load_variant_docs(out, v["name"])
        if docs:
            r = evalseg.evaluate_variant(docs, gts, job.get("thresholds", (0.1, 0.2, 0.3, 0.4, 0.5)))
            r["gates"] = evalseg.gates_for(r["best"])
            res[v["name"]] = r
    write_json(os.path.join(out, "eval.json"), res)
    table = {k: {"AP": (r["coco"] or {}).get("AP"), "AP50": (r["coco"] or {}).get("AP50"),
                 "thr": r["best_threshold"], **r["best"], "gates": r["gates"]} for k, r in res.items()}
    base, tiled = job.get("compare", {}).get("base"), job.get("compare", {}).get("tiled")
    if base in res and tiled in res:
        # Recall at each variant's best-F1 threshold, plus at the lowest threshold (pure coverage).
        lo = str(min(job.get("thresholds", (0.1,))))
        table["T1_tiling"] = evalseg.t1_tiling(res[base]["by_threshold"][lo]["recall"],
                                               res[tiled]["by_threshold"][lo]["recall"])
        table["T1_tiling"]["at_threshold"] = lo
    return table


def export_stage(job, out, best_variant):
    from .export_coco import segment_full_mask, to_coco
    from pycocotools import mask as mask_utils
    docs = list(load_variant_docs(out, best_variant).values())
    coco, results = to_coco(docs)
    write_json(os.path.join(out, f"coco_{best_variant}.json"), coco)
    # T8 round trip: every exported RLE decodes to exactly the original crop mask.
    bad, n = 0, 0
    ann = iter(coco["annotations"])
    for d in docs:
        W, H = d["size"]
        for s in d["segments"]:
            a = next(ann)
            m = mask_utils.decode({"size": [H, W], "counts": a["segmentation"]["counts"].encode("ascii")})
            n += 1
            bad += int(not np.array_equal(m, segment_full_mask(s, W, H)))
    from pycocotools.coco import COCO
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO()
        c.dataset = coco
        c.createIndex()
        if results:
            c.loadRes(results)
    return {"variant": best_variant, "annotations": n, "roundtrip_mismatch": bad,
            "T8": "PASS" if bad == 0 and n > 0 else "FAIL"}


def final_stage(job, out, images, variant, threshold):
    """Final deliverable: whole-object masks with an id inside each, as json + rendered jpg."""
    import cv2
    from .render import draw, finalize
    dst = os.path.join(out, "final")
    os.makedirs(dst, exist_ok=True)
    docs, n = load_variant_docs(out, variant), 0
    for path in images:
        name = os.path.basename(path)
        if name not in docs:
            continue
        doc = finalize(docs[name], threshold)
        stem = os.path.splitext(name)[0]
        write_json(os.path.join(dst, stem + ".json"), doc)
        cv2.imwrite(os.path.join(dst, stem + ".jpg"), draw(cv2.imread(path), doc))
        n += doc["n_segments"]
    return {"variant": variant, "threshold": threshold, "segments": n}


def next_actions(summary):
    acts = []
    st = summary["stages"]
    if any(s["status"] != "ok" for s in st.values()):
        acts.append("T0 FAIL: sửa lỗi trong ERROR_*.txt ở local, thêm test tái hiện, chạy lại (resume bỏ qua phần đã xong).")
    ev = st.get("eval", {}).get("result") or {}
    t1 = ev.get("T1_tiling")
    if t1:
        acts.append({"PASS": "T1 PASS: tiling thành mặc định; bước sau thêm exemplar (V3) và chạy trên 30 ảnh.",
                     "REVIEW": "T1 REVIEW: tiling có giúp ít; thử tile nhỏ hơn / tile theo dải kệ trước khi mở rộng.",
                     "FAIL": "T1 FAIL: tiling không tăng recall; xem overlay, thử tile theo dải kệ; nếu vẫn FAIL thì nhánh hybrid (detector box -> SAM3 box prompt)."}[t1["verdict"]])
    best = summary.get("best_variant")
    if best and best in ev:
        g = ev[best]["gates"]
        if g["T3_recall"] == "FAIL":
            acts.append(f"T3 FAIL ({best} recall {ev[best]['recall']}): cân nhắc hybrid detector SKU-110K -> SAM3 box prompt.")
        if g["T4_precision"] != "PASS":
            acts.append("T4: siết lọc hình học/dải kệ (không tăng ngưỡng score); xem FP trên overlay.")
        if g["T6_dup_rate"] == "FAIL" or g["T6_frag_merge"] == "FAIL":
            acts.append("T6: chỉnh ios/merge trên CPU bằng output đã lưu (không cần GPU).")
        if all(v == "PASS" for v in g.values()):
            acts.append("Mọi cổng segmentation PASS: sang recognition (R0 smoke Qwen) ở phiên sau.")
    ex = st.get("export", {}).get("result") or {}
    if ex.get("T8") == "FAIL":
        acts.append("T8 FAIL: sửa export_coco trước khi đưa sang CVAT.")
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stub", action="store_true", help="CPU fake model for dry-runs")
    a = ap.parse_args()
    job = json.load(open(a.job))
    os.makedirs(a.out, exist_ok=True)
    base = os.path.dirname(os.path.abspath(a.job))
    images_dir = os.path.join(base, job["images_dir"]) if not os.path.isabs(job["images_dir"]) else job["images_dir"]
    images = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))[: job.get("max_images", 10**6)]
    gts = json.load(open(os.path.join(images_dir, job.get("gt", "gt.json"))))
    ver_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION.json")
    summary = {"run_id": job["run_id"], "stub": a.stub, "n_images": len(images),
               "version": json.load(open(ver_file)) if os.path.exists(ver_file) else None,
               "job": job, "stages": {}}
    if a.stub:
        runner = StubRunner()
    else:
        from .seg import Sam3Runner
        runner = Sam3Runner(os.environ.get("AL_SAM3", job.get("model")))
    stage(a.out, "segment", lambda: segment_stage(job, a.out, runner, images), summary)
    stage(a.out, "eval", lambda: eval_stage(job, a.out, gts), summary)
    ev = summary["stages"]["eval"].get("result") or {}
    cands = {k: v for k, v in ev.items() if isinstance(v, dict) and "recall" in v}
    if cands:
        summary["best_variant"] = max(cands, key=lambda k: (cands[k]["AP"] or 0))
        stage(a.out, "export", lambda: export_stage(job, a.out, summary["best_variant"]), summary)
        thr = job.get("final_threshold", float(cands[summary["best_variant"]]["thr"]))
        stage(a.out, "final", lambda: final_stage(job, a.out, images, summary["best_variant"], thr), summary)
    summary["next_actions"] = next_actions(summary)
    write_json(os.path.join(a.out, "summary.json"), summary)
    print(json.dumps({k: summary[k] for k in ("best_variant", "next_actions") if k in summary},
                     ensure_ascii=False, indent=1))
    print(f"RUN_DONE {job['run_id']}", flush=True)


if __name__ == "__main__":
    main()
