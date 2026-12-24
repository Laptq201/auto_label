import json, sys
import numpy as np
sys.path.insert(0, '/home/jovyan/auto_label_eval')
import viz_run as V

run = json.load(open(V.RUN)); gt = json.load(open(V.GT))
run_ids = {i["file_name"]: i["id"] for i in run["images"]}
rows = []
for im in gt["images"]:
    name = im["file_name"]; H, W = im["height"], im["width"]
    gts = [a for a in gt["annotations"] if a["image_id"] == im["id"]]
    preds = [a for a in run["annotations"] if a["image_id"] == run_ids[name]]
    gm = [V.gt_mask(a, H, W) for a in gts]; pm = [V.pred_mask(a, H, W) for a in preds]
    iou = np.zeros((len(pm), len(gm)))
    for i, p in enumerate(pm):
        for j, g in enumerate(gm):
            inter = np.logical_and(p, g).sum()
            if inter: iou[i, j] = inter / np.logical_or(p, g).sum()
    mg, mp = set(), set()
    for i, j in sorted(((i, j) for i in range(len(pm)) for j in range(len(gm)) if iou[i, j] >= 0.5), key=lambda t: -iou[t]):
        if i in mp or j in mg: continue
        mp.add(i); mg.add(j)
    tp = len(mp); rows.append(dict(name=name, gt=len(gm), pred=len(pm), tp=tp, fp=len(pm)-tp, fn=len(gm)-tp,
                                   recall=round(tp/max(1,len(gm)),3), precision=round(tp/max(1,len(pm)),3), split=im["split"]))
json.dump(rows, open('per_image_stats.json','w'), indent=1)
rows.sort(key=lambda r: r["recall"])
print("name | split | gt | pred | tp | fp | fn | recall | precision")
for r in rows:
    print(f'{r["name"][:45]:45s} {r["split"]:5s} {r["gt"]:4d} {r["pred"]:4d} {r["tp"]:4d} {r["fp"]:4d} {r["fn"]:4d} {r["recall"]:.3f} {r["precision"]:.3f}')
print("MEDIAN recall", float(np.median([r["recall"] for r in rows])), "MEDIAN precision", float(np.median([r["precision"] for r in rows])))
print("SUM gt", sum(r["gt"] for r in rows), "SUM tp", sum(r["tp"] for r in rows), "SUM pred", sum(r["pred"] for r in rows))
