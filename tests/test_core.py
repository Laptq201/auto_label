import json
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as mu

from autolabel import modules, naming, score
from autolabel.common import full_rle, make_segment, rle_decode, rle_encode, to_json
from autolabel.export_coco import to_coco
from autolabel.post import postprocess_image
from autolabel.predict import predict, raw_path, write_gz
from autolabel.seg import StubRunner, detect, tile_grid
from autolabel.compare import compare
from autolabel.pf_rpn import mask_path
from autolabel.verify import cache_path, seg_key, view
from autolabel.task import TaskError, all_prompts, idle_settings, load_task, parse_task

W, H = 80, 60


def rect(x1, y1, x2, y2, s=0.9, H=H, W=W):
    m = np.zeros((H, W), bool)
    m[y1:y2, x1:x2] = True
    return make_segment(m, s)


def task(**kw):
    return parse_task({"task": "t", "classes": {"a": {"definition": "d", "prompts": {"a": 0.5}}}, **kw})


FILTERS = {"exclude": {"filter": ["exclude", "dedup", "shape"]}, "exclusive": {"filter": ["dedup", "shape", "exclusive"]}}


def save_raw(out, prompt, segs, name="x.jpg"):
    write_gz(raw_path(out, prompt, name), {"image": name, "size": [W, H], "segments": to_json(segs, prompt)})


def coco_gt(anns, masks=True, cats=("a",)):
    out = []
    for i, (cat, seg, *crowd) in enumerate(anns, 1):
        d = {"id": i, "image_id": 1, "category_id": cats.index(cat) + 1, "bbox": score.xywh(seg["bbox"]),
             "area": seg["area"], "iscrowd": int(bool(crowd))}
        if masks:
            r = full_rle({**seg, **to_json([seg], cat)[0]}, W, H)
            d["segmentation"] = {"size": r["size"], "counts": r["counts"].decode()}
        out.append(d)
    return {"images": [{"id": 1, "file_name": "x.jpg", "width": W, "height": H}], "annotations": out,
            "categories": [{"id": i, "name": c} for i, c in enumerate(cats, 1)]}


def test_crop_and_full_rle_match_the_real_mask():
    rng = np.random.default_rng(0)
    for _ in range(60):
        h, w = rng.integers(1, H + 1), rng.integers(1, W + 1)
        y, x = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
        full = np.zeros((H, W), bool)
        full[y:y + h, x:x + w] = rng.random((h, w)) > 0.5
        s = make_segment(full, 0.5)
        if s is None:
            continue
        assert np.array_equal(rle_decode(rle_encode(s["mask"]), *s["mask"].shape), s["mask"])
        assert np.array_equal(mu.decode(full_rle(to_json([s], "a")[0], W, H)).astype(bool), full)


def test_dedup_does_not_chain_neighbours():
    segs = [rect(0, 0, 30, 40, 0.9), rect(20, 0, 50, 40, 0.5), rect(40, 0, 70, 40, 0.8)]
    modules.dedup(segs, 0.3, "dedup")
    kept = modules.alive(segs)
    assert sorted(k["bbox"][0] for k in kept) == [0, 40]


def test_tile_grid_covers_image():
    cov = np.zeros((2048, 1536), bool)
    for x1, y1, x2, y2 in tile_grid(1536, 2048, 768, 0.25):
        cov[y1:y2, x1:x2] = True
    assert cov.all()


def test_object_cut_by_a_tile_is_dropped_but_kept_whole_from_the_next_tile():
    obj = (90, 30, 130, 70)

    class Img:
        def __init__(self, ox=0, oy=0, w=200, h=100):
            self.ox, self.oy, self.size = ox, oy, (w, h)

        def crop(self, tb):
            return Img(tb[0], tb[1], tb[2] - tb[0], tb[3] - tb[1])

    def runner(img, prompt, thr, **k):
        w, h = img.size
        m = np.zeros((h, w), bool)
        m[max(0, obj[1] - img.oy):max(0, obj[3] - img.oy), max(0, obj[0] - img.ox):max(0, obj[2] - img.ox)] = True
        s = make_segment(m, 0.9)
        return [s] if s else []
    p = {**task()["predict"], "tile": 120, "full_pass": False}
    segs = detect(runner, Img(), "x", p)
    assert segs and all(s["bbox"] == list(obj) for s in segs)


@pytest.mark.parametrize("bad, msg", [
    ({"clases": {}}, "unknown key 'clases'"),
    ({"classes": {"a": {"prompts": {"a": 0.5}}}}, "definition"),
    ({"classes": {"a": {"definition": "d", "prompts": {"a": 0.05}}}}, "threshold"),
    ({"classes": {"a": {"definition": "d", "prompts": {"a b": 0.5, "a_b": 0.5}}}}, "clashes"),
    ({"postprocess": {"exclusive_classes": [["a", "zz"]]}}, "zz"),
    ({"modules": {"understand": ["qwen"]}}, "'qwen' does not exist"),
    ({"modules": {"find": ["dedup"]}}, "belongs under 'filter'"),
    ({"modules": {"filter": ["exclude"]}}, "settings are empty"),
])
def test_bad_config_is_rejected_with_a_reason(bad, msg):
    with pytest.raises(TaskError, match=msg):
        parse_task({"task": "t", "classes": {"a": {"definition": "d", "prompts": {"a": 0.5}}}, **bad})


def test_shipped_tasks_load_and_template_demands_a_definition():
    assert load_task("tasks/retail_shelf.yaml")["classes"]["product"]["prompts"]
    with pytest.raises(TaskError, match="definition"):
        load_task("tasks/_template.yaml")


def test_nested_classes_survive_unless_declared_exclusive(tmp_path):
    save_raw(tmp_path, "person", [rect(10, 5, 40, 55, 0.9)])
    save_raw(tmp_path, "helmet", [rect(18, 5, 30, 15, 0.8)])
    base = {"task": "ppe", "classes": {"person": {"definition": "d", "prompts": {"person": 0.5}},
                                       "helmet": {"definition": "d", "prompts": {"helmet": 0.5}}}}
    d = postprocess_image(parse_task(base), tmp_path, "x.jpg")
    assert sorted(s["label"] for s in d["segments"]) == ["helmet", "person"]
    excl = parse_task({**base, "modules": FILTERS["exclusive"], "postprocess": {"exclusive_classes": [["person", "helmet"]]}})
    d = postprocess_image(excl, tmp_path, "x.jpg")
    assert [s["label"] for s in d["segments"]] == ["person"]


def test_exclude_removes_the_tray_but_not_the_product_inside_it(tmp_path):
    tray, tube = rect(0, 30, 80, 60, 0.9), rect(10, 32, 25, 58, 0.7)
    save_raw(tmp_path, "a", [tray, tube])
    save_raw(tmp_path, "tray", [rect(0, 31, 80, 60, 0.6)])
    d = postprocess_image(task(modules=FILTERS["exclude"], exclude={"prompts": {"tray": 0.4}}), tmp_path, "x.jpg")
    assert [s["bbox"] for s in d["segments"]] == [tube["bbox"]] and d["removed"]["exclude"] == 1


def test_weak_exclude_needs_one_clear_detection_in_the_image(tmp_path):
    a, b = rect(0, 0, 20, 20), rect(30, 0, 50, 20)
    cfg = task(modules=FILTERS["exclude"], exclude={"prompts": {"tray": 0.1}, "present_score": 0.4})
    for strong, left in ((0.25, 2), (0.5, 0)):
        save_raw(tmp_path, "a", [a, b])
        save_raw(tmp_path, "tray", [{**a, "score": strong}, {**b, "score": 0.12}])
        assert postprocess_image(cfg, tmp_path, "x.jpg")["n_segments"] == left


def test_each_prompt_has_its_own_threshold_and_ids_centers_are_valid(tmp_path):
    ell = np.zeros((H, W), bool)      # L shape: its bbox center is not on the object
    ell[5:55, 5:15] = ell[45:55, 5:70] = True
    save_raw(tmp_path, "p", [make_segment(ell, 0.9), rect(40, 5, 60, 25, 0.4)])
    save_raw(tmp_path, "q", [rect(41, 5, 60, 25, 0.35)])
    cfg = parse_task({"task": "t", "classes": {"a": {"definition": "d", "prompts": {"p": 0.6, "q": 0.3}}}})
    d = postprocess_image(cfg, tmp_path, "x.jpg")
    assert [(s["id"], s["source"]) for s in d["segments"]] == [(1, "p"), (2, "q")]
    for s, a in zip(d["segments"], to_coco(cfg, {"x.jpg": d})["annotations"]):
        x, y = s["center"]
        assert mu.decode(a["segmentation"])[y, x] == 1


def test_switched_off_module_does_nothing_and_costs_no_gpu(tmp_path):
    save_raw(tmp_path, "a", [rect(0, 0, 20, 20)])
    save_raw(tmp_path, "tray", [rect(0, 0, 20, 20)])
    off = task(exclude={"prompts": {"tray": 0.4}})
    assert postprocess_image(off, tmp_path, "x.jpg")["n_segments"] == 1
    assert all_prompts(off) == ["a"] and idle_settings(off) == ["exclude"]
    on = task(modules=FILTERS["exclude"], exclude={"prompts": {"tray": 0.4}})
    d = postprocess_image(on, tmp_path, "x.jpg")
    assert d["n_segments"] == 0 and d["dropped"][0]["by"] == "exclude" and all_prompts(on) == ["a", "tray"]


def test_new_modules_plug_in_without_touching_the_core(tmp_path, monkeypatch):
    monkeypatch.setattr(modules, "REGISTRY", dict(modules.REGISTRY))
    monkeypatch.setattr("autolabel.task.REGISTRY", modules.REGISTRY)

    @modules.register
    class Regions(modules.Module):
        name, stage = "regions", "find"

        def apply(self, ctx, segs):
            return segs + [{**rect(50, 0, 70, 20), "label": "a", "source": "regions", "margin": 0.4}]

    @modules.register
    class Namer(modules.Module):
        name, stage = "namer", "understand"

        def apply(self, ctx, segs):
            for s in modules.alive(segs):
                s["attributes"] = {"brand": "x"}
            return segs
    save_raw(tmp_path, "a", [rect(0, 0, 20, 20)])
    cfg = task(modules={"find": ["sam3", "regions"], "understand": ["namer"]})
    d = postprocess_image(cfg, tmp_path, "x.jpg")
    assert [(s["source"], s["attributes"]["brand"]) for s in d["segments"]] == [("a", "x"), ("regions", "x")]


def test_verify_accepts_drops_relabels_and_asks_for_missing_answers(tmp_path):
    img = tmp_path / "x.jpg"
    cv2.imwrite(str(img), np.zeros((60, 80, 3), np.uint8))
    boxes = [(0, .9, [.9, .05, .05]), (12, .9, [.1, .8, .1]), (24, .9, [.1, .1, .8]),      # keep, tray, junk
             (36, .4, [.8, .1, .1]), (48, .4, [.4, .3, .3]), (60, .1, [1, 0, 0])]         # rescue, unsure, too weak
    save_raw(tmp_path, "a", [rect(x, 0, x + 10, 20, s) for x, s, _ in boxes])
    cfg = task(modules={"understand": ["verify"]},
               verify={"labels": {"a": "an item", "tray": "a tray", "junk": "nothing"}, "drop": ["junk"]})
    with pytest.raises(modules.NotComputed):
        postprocess_image(cfg, tmp_path, "x.jpg")
    res = modules.REGISTRY["verify"].predict(cfg, [str(img)], tmp_path, stub=True, log=lambda *_: None)
    assert res["asked"] == 5
    segs = modules.alive(modules.run_until(cfg, tmp_path, "x.jpg", "verify")[1])
    by_x = {x: p for x, _, p in boxes}
    write_gz(cache_path(cfg, tmp_path, "dim", "x.jpg"),
             {"labels": [], "answers": {seg_key(s): by_x[s["bbox"][0]] for s in segs}})
    d = postprocess_image(cfg, tmp_path, "x.jpg")
    assert [(s["bbox"][0], s["label"]) for s in d["segments"]] == [(0, "a"), (12, "tray"), (36, "a")]
    assert d["removed"]["verify"] == 2
    off = task()
    assert postprocess_image(off, tmp_path, "x.jpg")["n_segments"] == 3
    with pytest.raises(TaskError, match="missing class 'a'"):
        task(modules={"understand": ["verify"]}, verify={"labels": {"tray": "x"}})


def test_pf_rpn_fills_gaps_but_never_replaces_a_text_detection(tmp_path):
    save_raw(tmp_path, "a", [rect(0, 0, 20, 20, 0.6)])
    rows = [("same object", rect(0, 0, 21, 20, 1.2), [0, 0, 21, 20]), ("new", rect(30, 0, 50, 20, 1.0), [30, 0, 50, 20]),
            ("weak", rect(55, 0, 75, 20, 0.85), [55, 0, 75, 20]), ("mask ignores box", rect(30, 30, 35, 35, 1.0), [30, 30, 60, 55])]
    write_gz(mask_path(tmp_path, "x.jpg"), {"image": "x.jpg", "size": [W, H], "predict": {}, "segments": [
        {**to_json([s], "pf_rpn")[0], "box": b} for _, s, b in rows]})
    cfg = task(modules={"find": ["sam3", "pf_rpn"]}, pf_rpn={"label": "a"})
    d = postprocess_image(cfg, tmp_path, "x.jpg")
    assert [(s["bbox"][0], s["source"]) for s in d["segments"]] == [(0, "a"), (30, "pf_rpn")]
    long = rect(30, 0, 34, 50, 1.0)                 # a thin object: dropped as a text sliver, kept from pf_rpn
    write_gz(mask_path(tmp_path, "t.jpg"), {"size": [W, H], "segments": [{**to_json([long], "p")[0], "box": [30, 0, 34, 50]}]})
    save_raw(tmp_path, "a", [rect(60, 0, 64, 50)], "t.jpg")
    thin = task(modules=cfg["modules"], pf_rpn={"label": "a"}, postprocess={"min_thickness": 0.4})
    assert [s["source"] for s in postprocess_image(thin, tmp_path, "t.jpg")["segments"]] == ["pf_rpn"]
    assert d["segments"][1]["score"] < 0.5 and d["segments"][1]["label"] == "a"
    gt = coco_gt([("a", rows[0][1]), ("a", rows[1][1])])
    got = {r["variant"]: r for r in compare(cfg, ["x.jpg"], tmp_path, gt, {"x.jpg"})}
    assert got["- pf_rpn"]["d_lost"] == 1 and got["- sam3"]["n_pred"] == 2
    with pytest.raises(TaskError, match="not a class"):
        task(modules={"find": ["pf_rpn"]}, pf_rpn={"label": "zz"})
    (tmp_path / "raw" / "a" / "x.json.gz").unlink()
    alone = task(modules={"find": ["pf_rpn"]}, pf_rpn={"label": "a"})
    assert postprocess_image(alone, tmp_path, "x.jpg")["n_segments"] == 2


def test_view_marks_the_segment_even_at_the_image_border():
    im = view(np.full((60, 60, 3), 200, np.uint8), rect(0, 0, 20, 40), "dim", 128)
    assert im.shape == (128, 128, 3) and (im == [255, 0, 0]).all(-1).sum() > 100


def test_compare_flips_each_module_and_counts_lost_objects(tmp_path):
    a, b = rect(0, 0, 20, 20), rect(30, 0, 50, 20)
    save_raw(tmp_path, "a", [a, b, rect(1, 0, 20, 20, 0.6)])
    save_raw(tmp_path, "tray", [b])
    cfg = task(exclude={"prompts": {"tray": 0.4}})
    rows = {r["variant"]: r for r in compare(cfg, ["x.jpg"], tmp_path, coco_gt([("a", a), ("a", b)]), {"x.jpg"})}
    assert rows["current"]["recall"] == 1.0 and rows["current"]["precision"] == 1.0
    assert (rows["+ exclude"]["d_lost"], rows["+ exclude"]["recall"]) == (1, 0.5)
    assert rows["- dedup"]["n_pred"] == 3
    (tmp_path / "raw" / "tray" / "x.json.gz").unlink()
    rows = compare(cfg, ["x.jpg"], tmp_path, coco_gt([("a", a), ("a", b)]), {"x.jpg"})
    assert any("skipped" in r for r in rows)


def test_shape_filters_drop_slivers_and_tiny_pieces(tmp_path):
    good = [rect(0, 0, 20, 30), rect(25, 0, 45, 30)]
    save_raw(tmp_path, "a", good + [rect(50, 0, 52, 40), rect(60, 0, 67, 7)])
    d = postprocess_image(task(postprocess={"min_area": 1, "min_thickness": 0.3, "min_area_rel": 0.2}),
                          tmp_path, "x.jpg")
    assert [s["bbox"] for s in d["segments"]] == [g["bbox"] for g in good]


def test_scoring_counts_mask_iou_dups_frags_and_ignore_regions():
    a, b = rect(0, 0, 20, 20), rect(30, 0, 50, 20)
    preds = [a, rect(1, 0, 20, 20, 0.8), rect(30, 0, 35, 9, 0.7), rect(60, 40, 75, 55, 0.6)]
    docs = {"x.jpg": {"segments": [{**p, **to_json([p], "a")[0]} for p in preds]}}
    m = score.evaluate(task(), docs, coco_gt([("a", a), ("a", b)]))
    r = m["classes"]["a"]
    assert m["iou_type"] == "mask" and (r["recall"], r["precision"]) == (0.5, 0.25)
    assert (r["dup_rate"], r["frag_merge_rate"]) == (0.25, 0.25) and r["gates"]["recall"] == "FAIL"
    ign = score.evaluate(task(), docs, coco_gt([("a", a), ("a", b), ("a", rect(55, 35, 80, 60), "crowd")]))
    assert ign["classes"]["a"]["n_pred"] == 3


def test_mask_scoring_sees_what_box_scoring_misses():
    ell = np.zeros((H, W), bool)
    ell[0:40, 0:5] = ell[35:40, 0:40] = True
    p = make_segment(ell, 0.9)
    docs = {"x.jpg": {"segments": [{**p, **to_json([p], "a")[0]}]}}
    full = [("a", rect(0, 0, 40, 40))]
    assert score.evaluate(task(), docs, coco_gt(full, masks=False))["classes"]["a"]["recall"] == 1.0
    assert score.evaluate(task(), docs, coco_gt(full))["classes"]["a"]["recall"] == 0.0


def test_ap_is_not_capped_at_100_detections():
    segs = [rect(x * 12, 0, x * 12 + 10, 10, H=20, W=2000) for x in range(150)]
    segs = [{**s, **to_json([s], "a")[0]} for s in segs]
    gts = [{"bbox": score.xywh(s["bbox"])} for s in segs]
    assert score.average_precision([(segs, gts, 2000, 20)], False, 300)["AP"] > 0.99


def test_gt_with_unknown_class_is_an_error():
    with pytest.raises(ValueError, match="zebra"):
        score.evaluate(task(), {}, coco_gt([("zebra", rect(0, 0, 5, 5))], cats=("zebra",)))


def test_predict_resumes_adds_prompts_and_invalidates_on_setting_change(tmp_path):
    Image.new("RGB", (120, 90)).save(tmp_path / "i.jpg")
    imgs, quiet = [str(tmp_path / "i.jpg")], lambda r: None
    two = {"a": {"definition": "d", "prompts": {"a": 0.5, "b": 0.5}}}
    run = lambda c: predict(c, imgs, str(tmp_path / "o"), StubRunner, log=quiet)
    assert run(task())["done"] == 1 and run(task())["done"] == 0
    r = run(task(classes=two))
    assert (r["done"], r["cached"]) == (1, 1)
    assert run(task(classes=two, predict={"tile": 60}))["done"] == 2


def cli(*args):
    return subprocess.run([sys.executable, "-m", "autolabel.pipeline", *map(str, args)],
                          capture_output=True, text=True)


def test_whole_pipeline_dry_run(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    gt = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "product"}]}
    for i in range(2):
        Image.new("RGB", (400, 300), (i * 50, 80, 80)).save(d / f"im{i}.jpg")
        gt["images"].append({"id": i + 1, "file_name": f"im{i}.jpg", "width": 400, "height": 300,
                             "split": ["dev", "test"][i]})
        gt["annotations"].append({"id": i + 1, "image_id": i + 1, "category_id": 1,
                                  "bbox": [54, 54, 42, 42], "area": 1764, "iscrowd": 0})
    (d / "gt.json").write_text(json.dumps(gt))
    withv = tmp_path / "verify.yaml"
    withv.write_text(open("tasks/retail_shelf.yaml").read().replace("understand: []", "understand: [verify, naming]"))
    base = [withv, "--images", d]
    r = cli("check", *base)
    assert r.returncode == 0 and "dev=1 test=1" in r.stdout and "box only" in r.stdout, r.stderr
    r = cli("all", *base, "--out", tmp_path / "o", "--stub")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "RUN_DONE retail_shelf"
    s = json.load(open(tmp_path / "o" / "summary.json"))
    assert set(s["label"]["scores"]) == {"dev", "test"} and s["next_actions"]
    assert len(list((tmp_path / "o" / "final").glob("*_view.jpg"))) == 2
    assert (tmp_path / "o" / "review.csv").exists() and (tmp_path / "o" / "coco.json").exists()
    r = cli("compare", *base, "--out", tmp_path / "o")
    assert r.returncode == 0 and "split: test" in r.stdout and "- shape" in r.stdout, r.stderr
    r = cli("tune", *base, "--out", tmp_path / "o")
    assert r.returncode == 0 and "accept" in json.load(open(tmp_path / "o" / "tune.json"))["verify"], r.stderr
    r = cli("tune", "tasks/retail_shelf.yaml", *base[1:], "--out", tmp_path / "o")
    assert r.returncode == 0 and "product" in json.load(open(tmp_path / "o" / "tune.json"))["prompts"], r.stderr


TYPES = ["beverage", "food", "oral_care", "body_care", "medicine_health", "feminine_hygiene", "air_freshener", "household_other"]


def test_naming_prompts_are_the_measured_ones():
    old = json.load(open("experiments/naming/prompts.json"))
    n = {"subject": "retail product", "types": TYPES}
    assert naming.prompt_text({**n, "prompt": "short"}) == old["p1"]
    assert naming.prompt_text({**n, "prompt": "read_first"}) == old["p2"]


def test_naming_cleans_and_merges_answers():
    c = lambda t: naming.clean(t, TYPES)
    assert c('```json\n{"brand": "Crest", "name": "null", "type": "oral_care"}\n```') == {"brand": "Crest", "name": None, "type": "oral_care"}
    assert c('{"brand": "Norvita", "name": 3, "type": "zebra"}') == {"brand": None, "name": None, "type": None} == c("no json")
    r = lambda b, n=None: {"brand": b, "name": n, "type": "food"}
    assert naming.merge([r("Coca-Cola"), r("COCA COLA", "Zero")]) == ({"brand": "Coca-Cola", "name": "Zero", "type": "food"}, False)
    assert naming.merge([r(None, "x"), r("Dove", "Bar")]) == ({"brand": "Dove", "name": "Bar", "type": "food"}, False)
    assert naming.merge([r("Dove", "a"), r("Axe", "b")]) == ({"brand": None, "name": None, "type": "food"}, True)
    assert naming.merge([r(None)])[1] is True


def test_naming_reads_look_alikes_once_and_can_be_regrouped_on_cpu(tmp_path, monkeypatch):
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :40] = (250, 5, 5)
    img[:, 40:] = (5, 250, 5)
    Image.fromarray(img).save(tmp_path / "x.png")
    segs = [rect(2, 2, 14, 20), rect(20, 2, 34, 20), rect(4, 30, 15, 50), rect(50, 2, 64, 20)]
    save_raw(tmp_path, "a", segs, "x.png")
    seen = []

    class Reader:
        def __init__(self, repo): pass

        def __call__(self, crops, text, side):
            seen.extend(crops)
            return ['{"brand": "%s", "type": "food"}' % ("Red" if c.reshape(-1, 3).mean(0)[0] > 100 else "Green") for c in crops]
    monkeypatch.setattr(naming, "StubReader", Reader)
    cfg = task(modules={"understand": ["naming"]}, naming={"types": TYPES, "reads_per_group": 1})
    m, quiet = modules.REGISTRY["naming"], lambda r: None
    with pytest.raises(modules.NotComputed):
        postprocess_image(cfg, tmp_path, "x.png")
    res = m.predict(cfg, [str(tmp_path / "x.png")], str(tmp_path), stub=True, log=quiet)
    assert (res["segments"], res["groups"], res["read"], len(seen)) == (4, 2, 2, 2)
    d = postprocess_image(cfg, tmp_path, "x.png")
    assert sorted(s["attributes"]["brand"] for s in d["segments"]) == ["Green", "Red", "Red", "Red"]
    assert [r["count"] for r in naming.table({"x.png": d})] == [3, 1]
    assert to_coco(cfg, {"x.png": d})["annotations"][0]["attributes"]["brand"] == "Red"
    every = task(modules=cfg["modules"], naming={"types": TYPES, "same_item": 1.01})
    with pytest.raises(modules.NotComputed):
        postprocess_image(every, tmp_path, "x.png")
    assert m.predict(every, [str(tmp_path / "x.png")], str(tmp_path), stub=True, log=quiet)["read"] == 2
    assert postprocess_image(every, tmp_path, "x.png")["segments"][3]["attributes"]["group"] == 4
    assert postprocess_image(modules.masks_only(every), tmp_path, "x.png")["n_segments"] == 4


def test_covered_size_ref_ignores_many_small_background_items():
    from autolabel.modules import typical_area
    areas = [100] * 5 + [10] * 20
    assert typical_area(areas) == 10 and typical_area(areas, "covered") == 100
    assert typical_area([], "covered") == 0.0


def test_iter_mask_chunks_bounded_and_complete():
    """Chunks stay within the pixel budget and together yield every query above the threshold."""
    import torch
    from types import SimpleNamespace

    from autolabel.seg import iter_mask_chunks

    Q, H, W = 10, 20, 30
    logits = torch.linspace(-2, 2, Q).reshape(1, Q)
    out = SimpleNamespace(pred_logits=logits, pred_boxes=torch.zeros(1, Q, 4),
                          pred_masks=torch.zeros(1, Q, H, W), presence_logits=None)

    class FakeProc:
        def post_process_instance_segmentation(self, part, threshold, mask_threshold, target_sizes):
            n = part.pred_logits.shape[1]
            masks = torch.zeros(n, *target_sizes[0], dtype=torch.long)
            masks[:, 0:2, 0:3] = 1
            return [{"masks": masks, "scores": torch.full((n,), 0.9)}]

    chunks = list(iter_mask_chunks(FakeProc(), out, 0.5, 0.5, (H, W), max_pixels=H * W * 3))
    kept = int((torch.sigmoid(logits) > 0.5).sum())
    sizes = [len(scores) for _, scores in chunks]
    assert sum(sizes) == kept
    assert max(sizes) <= 3
    assert all(m.dtype == bool and m.shape[1:] == (H, W) for m, _ in chunks)


def test_make_segment_does_not_keep_full_mask_alive():
    """A segment must own its crop; a view would keep the full-size mask (and its chunk) in RAM."""
    full = np.zeros((200, 300), dtype=bool)
    full[10:20, 30:50] = True
    seg = make_segment(full, 0.7)
    assert not np.shares_memory(seg["mask"], full)
    assert seg["mask"].base is None or not np.shares_memory(seg["mask"].base, full)
    assert seg["area"] == 200
