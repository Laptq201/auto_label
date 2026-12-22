"""Score segments against SKU-110K box GT (mask -> bbox) and apply the plan's PASS/REVIEW/FAIL gates.

GT file: {"<image file name>": {"size": [W, H], "boxes": [[x, y, w, h], ...]}}
Pred: segments.json written by run_session (bbox xyxy, score).
"""
import numpy as np


def iou_matrix(p, g):
    """p: (N,4) xyxy, g: (M,4) xyxy -> (N,M) IoU, plus inter/pred-area (N,M)."""
    if len(p) == 0 or len(g) == 0:
        z = np.zeros((len(p), len(g)))
        return z, z
    ix = np.clip(np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]), 0, None)
    inter = ix * iy
    pa = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    ga = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    iou = inter / np.maximum(pa[:, None] + ga[None, :] - inter, 1e-9)
    iop = inter / np.maximum(pa[:, None], 1e-9)
    return iou, iop


def gt_xyxy(boxes_xywh):
    g = np.asarray(boxes_xywh, dtype=float).reshape(-1, 4)
    g[:, 2] += g[:, 0]
    g[:, 3] += g[:, 1]
    return g


def match_image(pred_boxes, scores, gt, iou_thr=0.5):
    """Greedy score-ordered matching. Returns counts dict."""
    p = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores, dtype=float))
    p = p[order]
    iou, iop = iou_matrix(p, gt)
    taken = np.zeros(len(gt), dtype=bool)
    tp = dup = frag = merged = fp = 0
    for i in range(len(p)):
        if len(gt) == 0:
            fp += 1
            continue
        cand = np.where(~taken & (iou[i] >= iou_thr))[0]
        if len(cand):
            taken[cand[np.argmax(iou[i, cand])]] = True
            tp += 1
        elif iou[i].max() >= iou_thr:
            dup += 1
        elif iop[i].max() >= 0.8:
            frag += 1
        else:
            cx = (gt[:, 0] + gt[:, 2]) / 2
            cy = (gt[:, 1] + gt[:, 3]) / 2
            inside = (cx >= p[i, 0]) & (cx <= p[i, 2]) & (cy >= p[i, 1]) & (cy <= p[i, 3])
            if inside.sum() >= 2:
                merged += 1
            else:
                fp += 1
    return {"n_gt": int(len(gt)), "n_pred": int(len(p)), "tp": tp, "dup": dup,
            "frag": frag, "merged": merged, "fp": fp}


def summarize(counts):
    n_gt = sum(c["n_gt"] for c in counts)
    n_pred = sum(c["n_pred"] for c in counts)
    tp = sum(c["tp"] for c in counts)
    rel = [abs(c["n_pred"] - c["n_gt"]) / max(1, c["n_gt"]) for c in counts]
    return {
        "images": len(counts), "n_gt": n_gt, "n_pred": n_pred,
        "recall": round(tp / max(1, n_gt), 4),
        "precision": round(tp / max(1, n_pred), 4),
        "dup_rate": round(sum(c["dup"] for c in counts) / max(1, n_pred), 4),
        "frag_merge_rate": round(sum(c["frag"] + c["merged"] for c in counts) / max(1, n_pred), 4),
        "count_err_median": round(float(np.median(rel)) if rel else 0.0, 4),
    }


def coco_ap(preds, gts, max_dets=300):
    """Box AP with pycocotools at maxDets 300 (default 100 would cap dense shelves)."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return None
    import contextlib
    import io
    images, anns, dets = [], [], []
    for i, name in enumerate(sorted(gts)):
        W, H = gts[name]["size"]
        images.append({"id": i, "file_name": name, "width": W, "height": H})
        for b in gts[name]["boxes"]:
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1, "bbox": list(map(float, b)),
                         "area": float(b[2] * b[3]), "iscrowd": 0})
        for b, s in preds.get(name, []):
            dets.append({"image_id": i, "category_id": 1, "score": float(s),
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    if not dets:
        return {"AP": 0.0, "AP50": 0.0}
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "object"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 100, max_dets]
        ev.evaluate()
        ev.accumulate()
    # Do not use ev.summarize(): its AP lines are hardcoded to maxDets=100 whatever params say.
    prec = ev.eval["precision"][:, :, :, 0, len(ev.params.maxDets) - 1]  # [T, R, K], area 'all'

    def mean_valid(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else 0.0

    return {"AP": round(mean_valid(prec), 4), "AP50": round(mean_valid(prec[0]), 4)}


def evaluate_variant(seg_files, gts, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5)):
    """seg_files: {image name: segments.json dict}. Returns AP + metrics per score threshold."""
    preds = {n: [(s["bbox"], s["score"]) for s in d["segments"]] for n, d in seg_files.items()}
    res = {"coco": coco_ap(preds, {n: gts[n] for n in seg_files}), "by_threshold": {}}
    for t in thresholds:
        counts = []
        for n, items in preds.items():
            kept = [(b, s) for b, s in items if s >= t]
            counts.append(match_image([b for b, _ in kept], [s for _, s in kept], gt_xyxy(gts[n]["boxes"])))
        res["by_threshold"][str(t)] = summarize(counts)
    best = max(res["by_threshold"].items(),
               key=lambda kv: 2 * kv[1]["recall"] * kv[1]["precision"] / max(1e-9, kv[1]["recall"] + kv[1]["precision"]))
    res["best_threshold"] = best[0]
    res["best"] = best[1]
    return res


# Gates from the plan report (T1, T3-T6). Values are project proposals, not an industry standard.
def gate(value, pass_if, review_if):
    if pass_if(value):
        return "PASS"
    return "REVIEW" if review_if(value) else "FAIL"


def gates_for(best):
    return {
        "T3_recall": gate(best["recall"], lambda v: v >= 0.95, lambda v: v >= 0.85),
        "T4_precision": gate(best["precision"], lambda v: v >= 0.90, lambda v: v >= 0.80),
        "T5_count_err": gate(best["count_err_median"], lambda v: v <= 0.05, lambda v: v <= 0.10),
        "T6_dup_rate": gate(best["dup_rate"], lambda v: v <= 0.02, lambda v: v <= 0.05),
        "T6_frag_merge": gate(best["frag_merge_rate"], lambda v: v <= 0.03, lambda v: v <= 0.08),
    }


def t1_tiling(recall_base, recall_tiled):
    d = recall_tiled - recall_base
    return {"delta_recall": round(d, 4),
            "verdict": "PASS" if d >= 0.10 else ("REVIEW" if d >= 0.03 else "FAIL")}
