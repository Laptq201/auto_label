import json
import subprocess
import sys

import numpy as np
from PIL import Image

from autolabel import evalseg
from autolabel.common import dedup_greedy, make_segment, merge_unionfind, rle_decode, rle_encode, to_json
from autolabel.export_coco import segment_full_mask, to_coco
from autolabel.seg import run_variant, tile_grid


def rect(H, W, x1, y1, x2, y2, s=0.9):
    m = np.zeros((H, W), bool)
    m[y1:y2, x1:x2] = True
    return make_segment(m, s)


def test_rle_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = rng.random((rng.integers(1, 30), rng.integers(1, 30))) > 0.5
        assert np.array_equal(rle_decode(rle_encode(m), *m.shape), m)


def test_unionfind_chains_neighbours_but_greedy_does_not():
    # A-B overlap, B-C overlap, A-C do not: union-find merges all three, greedy keeps A and C.
    a, b, c = rect(50, 100, 0, 0, 30, 40, 0.9), rect(50, 100, 20, 0, 50, 40, 0.5), rect(50, 100, 40, 0, 70, 40, 0.8)
    assert len(merge_unionfind([a, b, c], iou_thr=0.1, iom_thr=0.3)) == 1
    kept = dedup_greedy([a, b, c], ios_thr=0.3)
    assert sorted(k["bbox"][0] for k in kept) == [0, 40]


def test_tile_grid_covers_image():
    tiles = tile_grid(1536, 2048, 768, 0.25)
    cov = np.zeros((2048, 1536), bool)
    for x1, y1, x2, y2 in tiles:
        assert x2 - x1 <= 768 and y2 - y1 <= 768
        cov[y1:y2, x1:x2] = True
    assert cov.all()


def test_tiled_object_on_tile_border_counted_once():
    W, H = 200, 100
    obj = (90, 30, 130, 70)  # straddles the seam of 120-px tiles

    class R:
        forwards = 0

        def __call__(self, img, prompt, threshold, **k):
            # Locate the crop by a marker pixel encoding the offset.
            arr = np.array(img)
            ox, oy = int(arr[0, 0, 0]), int(arr[0, 0, 1])
            w, h = img.size
            m = np.zeros((h, w), bool)
            x1, y1, x2, y2 = obj[0] - ox, obj[1] - oy, obj[2] - ox, obj[3] - oy
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                m[y1:y2, x1:x2] = True
                return [make_segment(m, 0.9)]
            return []

    class Img:
        def __init__(self, ox=0, oy=0, w=W, h=H):
            self.ox, self.oy, self.size = ox, oy, (w, h)

        def crop(self, tb):
            return Img(self.ox + tb[0], self.oy + tb[1], tb[2] - tb[0], tb[3] - tb[1])

        def __array__(self, dtype=None, copy=None):
            a = np.zeros((self.size[1], self.size[0], 3), np.uint8)
            a[0, 0, 0], a[0, 0, 1] = self.ox, self.oy
            return a

    segs, n_raw = run_variant(R(), Img(), {"mode": "tiled", "prompt": "x", "threshold": 0.1, "tile": 120,
                                           "overlap": 0.25, "merge": "greedy", "ios": 0.6})
    assert n_raw >= 2
    assert len(segs) == 1 and segs[0]["bbox"] == list(obj)


def test_match_counts():
    gt = evalseg.gt_xyxy([[0, 0, 10, 10], [20, 0, 10, 10], [40, 0, 10, 10]])
    pred = [[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10], [100, 100, 110, 110], [20, 0, 25, 9]]
    c = evalseg.match_image(pred, [0.9, 0.8, 0.7, 0.6, 0.5], gt)
    assert (c["tp"], c["dup"], c["fp"], c["frag"]) == (2, 1, 1, 1)
    s = evalseg.summarize([c])
    assert s["recall"] == round(2 / 3, 4) and s["precision"] == 0.4


def test_coco_ap_perfect_and_maxdets():
    boxes = [[x * 12, 0, 10, 10] for x in range(150)]  # 150 objects > default maxDets 100
    gts = {"a.jpg": {"size": [2000, 20], "boxes": boxes}}
    preds = {"a.jpg": [([b[0], b[1], b[0] + b[2], b[1] + b[3]], 0.9) for b in boxes]}
    assert evalseg.coco_ap(preds, gts)["AP"] > 0.99


def test_export_roundtrip():
    from pycocotools import mask as mu
    segs = [rect(40, 60, 5, 5, 20, 30), rect(40, 60, 30, 10, 59, 39, 0.4)]
    doc = {"image": "x.jpg", "size": [60, 40], "segments": to_json(segs, "box")}
    coco, res = to_coco([doc])
    for a, s in zip(coco["annotations"], doc["segments"]):
        m = mu.decode({"size": [40, 60], "counts": a["segmentation"]["counts"].encode()})
        assert np.array_equal(m, segment_full_mask(s, 60, 40))
        assert a["iscrowd"] == 0 and len(a["bbox"]) == 4


def test_session_dry_run(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    gt = {}
    for i in range(2):
        Image.new("RGB", (400, 300), (i * 50, 80, 80)).save(img_dir / f"im{i}.jpg")
        gt[f"im{i}.jpg"] = {"size": [400, 300], "boxes": [[54, 54, 42, 42], [104, 4, 42, 42]]}
    (img_dir / "gt.json").write_text(json.dumps(gt))
    job = json.load(open("jobs/pilot.json"))
    job["images_dir"] = str(img_dir)
    for v in job["variants"]:
        if v["mode"] == "tiled":
            v["tile"] = 200
    jp = tmp_path / "job.json"
    jp.write_text(json.dumps(job))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "autolabel.run_session", str(jp), "--out", str(out), "--stub"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "RUN_DONE pilot1"
    s = json.load(open(out / "summary.json"))
    assert all(st["status"] == "ok" for st in s["stages"].values()), s["stages"]
    assert s["stages"]["export"]["result"]["T8"] == "PASS"
    assert "T1_tiling" in s["stages"]["eval"]["result"] and s["next_actions"]
    assert len(list((out / "final").glob("*.jpg"))) == 2
    # Resume: second run does no segmentation work.
    r2 = subprocess.run([sys.executable, "-m", "autolabel.run_session", str(jp), "--out", str(out), "--stub"],
                        capture_output=True, text=True)
    s2 = json.load(open(out / "summary.json"))
    assert s2["stages"]["segment"]["result"]["done"] == 0


def test_final_center_is_inside_mask_and_ids_are_sequential():
    from autolabel.render import finalize
    m = np.zeros((60, 80), bool)
    m[5:55, 5:15] = True   # L shape: the bbox center is not on the object
    m[45:55, 5:70] = True
    doc = {"image": "x.jpg", "size": [80, 60],
           "segments": to_json([make_segment(m, 0.9), rect(60, 80, 40, 5, 60, 25, 0.8),
                                rect(60, 80, 62, 5, 70, 15, 0.2)], "product")}
    f = finalize(doc, 0.5)
    assert [s["id"] for s in f["segments"]] == [1, 2]
    for s in f["segments"]:
        x, y = s["center"]
        assert segment_full_mask(s, 80, 60)[y, x]


def test_ensemble_uses_per_prompt_threshold_and_dedups():
    from autolabel.ensemble import combine
    a = {"image": "x", "size": [80, 60], "variant": {"name": "a"},
         "segments": to_json([rect(60, 80, 0, 0, 20, 20, 0.9), rect(60, 80, 30, 0, 50, 20, 0.4)], "product")}
    b = {"image": "x", "size": [80, 60], "variant": {"name": "b"},
         "segments": to_json([rect(60, 80, 1, 0, 20, 20, 0.5), rect(60, 80, 30, 0, 50, 20, 0.45)], "box")}
    d = combine([(a, 0.6), (b, 0.3)])
    assert sorted(s["bbox"][0] for s in d["segments"]) == [0, 30]
