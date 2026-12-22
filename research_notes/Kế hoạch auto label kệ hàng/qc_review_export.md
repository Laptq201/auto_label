# QC, evaluation, human-in-the-loop review and export for auto-generated instance segmentation labels (as of Dec 2026)

Codebase context (read directly from ~/code/auto_label, not from the web). These details drive several export gotchas below:
- `pipeline/segment_text.py` (SAM3 via `transformers.Sam3Model`) writes `segments.json` with per-segment `id, label, score, members, bbox=[x1,y1,x2,y2], size=[h,w], area, rle`.
- The `rle` is a **plain Python list of counts (uncompressed), column-major, relative to the bbox crop, not the full image**. The file's `rle_note` says "COCO-style RLE, column-major, on the bbox crop given by size". The bbox is **xyxy**, while COCO uses **xywh**.
- So segments.json is not COCO-loadable as is. Each mask must be pasted into a full H×W canvas and re-encoded, and the bbox converted to xywh.
- `score` is already stored per segment and can feed confidence-based triage. `members` counts how many raw masks were merged into a segment, which could serve as a merge/fragment signal.

## 1. Metrics for auto-label quality against a small ground-truth (GT) set

### Takeaway
Use COCO-style mask evaluation (pycocotools or faster-coco-eval, or FiftyOne `evaluate_detections(use_masks=True)`). Report AP, AP50, AP75 and AR on a small hand-corrected GT set, plus per-image count error (MAE/RMSE) as in SKU-110K. Raise `maxDets` above COCO's default of 100, because dense shelves average about 147 objects per image. Recall matters more than precision: in a 2025 study, recall predicted downstream training quality better than precision or F1.

### Cited Findings
- **pycocotools defaults:** 10 IoU thresholds from 0.50 to 0.95 in steps of 0.05, 101 recall points, **maxDets = [1, 10, 100]**, and area ranges split at 32² and 96². `summarize()` returns 12 stats: AP, AP50, AP75, APs/m/l, AR@1/10/100, ARs/m/l@100 — [cocoeval.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py)
- **Crowd handling in pycocotools:** a GT with `iscrowd=1` is forced to `ignore` (`gt['ignore'] = 'iscrowd' in gt and gt['iscrowd']`, which overwrites any existing ignore flag). One crowd GT can match many detections. Matching is per category when `useCats=1`, the default — [cocoeval.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py)
- **Dense retail benchmark SKU-110K** (Goldman et al., CVPR 2019): 11,762 images, **147.4 objects per image on average**. Metrics are AP@[.5:.95], AP.75, **AR300** (max 300 detections), precision at recall 0.5, and **counting MAE and RMSE** (absolute or squared difference between predicted and true counts per image). The best method scored AP .492, AP.75 .556, AR300 .554, MAE 14.5, RMSE 24.0. RetinaNet scored AP .455, MAE 16.6 — [arXiv 1904.00853](https://ar5iv.arxiv.org/html/1904.00853)
- **FiftyOne `evaluate_detections`:** COCO-style by default, with Open Images-style as an alternative. Instance segmentation uses mask IoU when `use_masks=True`. `compute_mAP=True` adds mAP, mAR and PR curves, with `iou_threshs` for the sweep. The default matching `iou` is 0.50 — [FiftyOne detection eval docs](https://docs.voxel51.com/user_guide/evaluation/detections.html); [search summary of FiftyOne docs/API](https://docs.voxel51.com/api/fiftyone.utils.eval.coco.html)
- **FiftyOne evaluation patches:** `to_evaluation_patches(eval_key)` creates one sample per TP, FP and FN, each with `type` and `iou` fields. This gives a browsable list of misses and spurious masks. The quickstart example shows `{'fn': 246, 'fp': 4131, 'tp': 986}` — [FiftyOne docs](https://docs.voxel51.com/user_guide/evaluation/detections.html)
- **faster-coco-eval:** a C++ drop-in replacement for pycocotools (`faster_coco_eval.init_as_pycocotools()`). Its README reports a 5.5× speedup on a bbox benchmark, with no segm speedup figure given. It supports bbox, segm and keypoints, boundary evaluation for segmentation, LVIS, PR curves, confusion matrices and error visualization — [GitHub README](https://github.com/MiXaiLL76/faster_coco_eval)
- **Boundary IoU** (Cheng et al., CVPR 2021) defines Boundary AP to measure mask-boundary quality, which standard mask IoU under-weights for large objects. Secondary sources describe the boundary band as 2% of the image diagonal (d = 0.02·√(H²+W²)). I did not verify that value in the paper's own text — [arXiv 2103.16562](https://arxiv.org/abs/2103.16562); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)
- **Voxel51 auto-labeling study** (arXiv 2506.02359, 2025; boxes, not masks). Auto-label precision and recall against human labels for YOLO-World at confidence 0.2 / 0.5 / 0.8:
  - COCO: precision .563 / .787 / .940, recall .671 / .517 / .296
  - VOC: precision .596 / .786 / .937, recall .893 / .785 / .558
  - "High recall predicted downstream performance better than high F1 or precision"
  — [arXiv 2506.02359](https://arxiv.org/html/2506.02359)

### Inferences
- **maxDets for dense shelves:** with about 150 products per image, the default maxDets of 100 silently caps recall, so AR@100 and AP are wrong. Set `params.maxDets = [1, 100, 300]` (or 500), as SKU-110K did with AR300. `summarize()` hard-codes some maxDets indices, so read `eval.stats` carefully or write a custom summary.
- **Single-class runs:** each SAM3 run uses one text prompt (`label = args.text`, for example "product"), so evaluate with `useCats=0`, or map everything to a single category, so class names don't confound mask quality.
- **Metrics to compute from the GT matching (proposed definitions):**
  - **Recall@0.5:** TP / GT.
  - **Precision@0.5:** TP / predictions.
  - **Duplicate rate:** share of predictions whose best IoU is ≥ 0.5 with a GT already matched by a higher-score prediction. These are the FPs that COCO counts against an already-matched GT.
  - **Fragment rate:** share of GT objects covered by two or more predictions, each with IoM (intersection over the smaller mask) ≥ 0.8 but IoU < 0.5 with that GT.
  - **Merge rate:** share of predictions overlapping two or more GTs, each with IoM ≥ 0.5.
  - **Unknown rate:** share of predictions with no GT at IoU ≥ 0.1. These are background or shelf parts labelled as product.
  - **Count error:** per-image |n_pred − n_gt| and relative error (MAE as in SKU-110K).
  None of these beyond COCO's own outputs are standard library outputs. They are about 50 lines on top of the pycocotools IoU matrix (`maskUtils.iou`).
- **Mask quality versus detection quality:** report AP50 or recall@0.5 for "did we find it", and AP75 or mean IoU of matched pairs (plus Boundary IoU if edges matter) for "is the mask tight".

### Gaps
- **GT set size:** I found no primary source on how many GT images are needed to validate auto labels. A rough statistical estimate (my inference, not sourced): 20–30 fully corrected shelf images ≈ 3,000–4,500 objects. That gives a binomial 95% confidence half-width of about ±1% on a recall near 0.9 if objects were independent. They are clustered by image, so bootstrap over images and expect wider intervals. Variety (stores, lighting, angles) matters more than raw count, so pick images that span conditions.
- **Boundary IoU band width:** not confirmed from the paper's text.
- **Default IoU sweep in FiftyOne `iou_threshs`:** not confirmed from the docs. It presumably follows COCO's 0.50:0.95.

## 2. Label-quality checks without GT (confidence, agreement, outlier detection)

### Takeaway
SAM's own data pipeline shows the standard no-GT filters: predicted IoU ≥ 0.88, stability score ≥ 0.95 (mask IoU across ±1 logit thresholds), NMS 0.7, and dropping masks that cover ≥ 95% of the image. With those filters, 94% of automatic masks were within IoU > 0.9 of professionally corrected versions. For ranking likely errors, cleanlab ObjectLab (boxes only) and FiftyOne Brain mistakenness/hardness need a second model's predictions to compare against.

### Cited Findings
- **SAM SA-1B automatic stage filters** (Appendix B):
  - Keep masks with predicted IoU ≥ **88.0**.
  - Stability score ≥ **95.0**, where stability is the IoU between masks thresholded at logits −1 and +1.
  - Greedy box NMS at **0.7**, within crops and across crops.
  - Remove masks covering **≥ 95% of the image**.
  — [SAM paper, arXiv 2304.02643](https://ar5iv.labs.arxiv.org/html/2304.02643)
- **SA-1B quality audit:** 500 random images (~50k masks) were corrected by professional annotators. **94% of pairs had IoU > 90%** and **97% had IoU > 75%**. Human raters scored SAM masks on a 1–10 scale, with mean ratings between 7 and 9 — [SAM paper](https://ar5iv.labs.arxiv.org/html/2304.02643)
- **SAM paper's caution on GT:** IoU against GT has biases, so they also used human ratings of boundary cleanliness — [SAM paper](https://ar5iv.labs.arxiv.org/html/2304.02643)
- **cleanlab ObjectLab** (`cleanlab.object_detection`):
  - Inputs: `labels` (per image, class indices plus `bboxes` in xyxy) and `predictions` (per image, per class, rows of `[x1,y1,x2,y2,prob]`). No images needed.
  - Flags three error types: overlooked objects, wrong class, and badly located boxes.
  - Functions: `get_label_quality_scores` (0–1 per image, lower is worse), `find_label_issues`, and `issues_from_scores(scores, threshold=0.5)`.
  - Recommends out-of-sample predictions via K-fold cross-validation.
  - Box-based only; segmentation masks are not used.
  — [cleanlab OD tutorial](https://docs.cleanlab.ai/master/tutorials/object_detection.html); [ObjectLab paper arXiv 2309.00832](https://arxiv.org/abs/2309.00832)
- **cleanlab segmentation module:** semantic segmentation only. It needs per-pixel `pred_probs` and scores each image, with lowest scores most likely mislabeled. Sources disagree on the import path (`cleanlab.segmentation` vs `cleanlab.semantic_segmentation`), so check the installed version — [cleanlab blog](https://cleanlab.ai/blog/learn/cleanlab-2.5); [arXiv 2307.05080](https://arxiv.org/html/2307.05080v1)
- **FiftyOne Brain:**
  - **Mistakenness** finds possible label mistakes and works on detections (missed objects, incorrect annotations, localization issues). Logits help.
  - **Hardness:** how hard a sample is for the model.
  - **Uniqueness and representativeness:** need no labels; useful for choosing what to annotate.
  - **Near/exact duplicate detection** and **leaky-split detection**.
  — [FiftyOne Brain docs](https://docs.voxel51.com/brain/index.html)
- **Prior evidence on dense retail:** an early (2023) Roboflow test of Grounding DINO on a retail-cooler dataset found it "identify[ied] some bottles, but not most"; dense shelves were largely unannotated. Abstract classes like "empty shelf space" were never detected. The evaluation was qualitative: 16 random images per dataset, confidence > 0.5 — [Roboflow blog](https://roboflow.com/blog/ai-vs-human-labeled-data)

### Inferences
- **Concrete no-GT checks for this pipeline:**
  1. Per-segment SAM3 `score` histogram, plus stability score if logits can be exposed.
  2. Geometric sanity:
     - area outliers: robust z-score of log-area within an image or shelf band
     - aspect-ratio outliers
     - masks touching the image border
     - masks with more than one connected component (fragmented)
     - holes
  3. Overlap checks:
     - pairwise IoM > 0.5 among kept masks: merge leftovers or duplicates
     - a mask whose IoM with two or more neighbours is high: a merge of several products
  4. Shelf consistency: products should sit inside shelf bands (`shelf/shelf_bands.py` already exists), so masks crossing a band boundary are suspicious. Per-band count and coverage give a quick "gap" detector: band pixels not covered by any product mask.
  5. Cross-model agreement: run a second detector (e.g. a SKU-110K-trained YOLO or Grounding DINO with box prompts). Matched-pair IoU below 0.5, or objects found by only one model, go to review. This is effectively what ObjectLab and mistakenness formalize.
- **Using cleanlab on masks:** convert masks to xyxy boxes (already in segments.json), treat the auto labels as `labels` and a second model's output as `predictions`.
- **Ranking for review:** a per-image "suspicion score" = fraction of segments failing any check. This is a cheap stand-in until a trained model exists.

### Gaps
- No published thresholds specific to SAM3 (as opposed to SAM1) score or stability were found. The SAM1 values (0.88 / 0.95) are the only sourced reference.
- FiftyOne `compute_mistakenness` field names and exact inputs were not retrieved (the page was truncated). I did not verify `possible_missing` / `possible_spurious`.

## 3. Human-in-the-loop review: tools, correction time, prioritization

### Takeaway
Of the tools covered here, CVAT and Label Studio import model masks as editable pre-annotations, and FiftyOne is best for browsing and triage (evaluation patches, Brain rankings). Published time savings from pre-annotation range from about 25% to about 80%, depending on task and baseline. Plan for correction-time measurement rather than assuming a number.

### Cited Findings
- **CVAT COCO 1.0 import:** supports bounding boxes (when `segmentation` is empty), polygons and **masks**, plus attributes and `track_id`. Upload a `.json` or a `.zip` laid out as `images/<subset>/` and `annotations/instances_<subset>.json` (without images). `licenses` and `info` are not required — [CVAT COCO format docs](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/)
- **CVAT COCO export:**
  - The `is_crowd` attribute selects RLE mask (1) or polygons (0). When unset, the source shape type is used.
  - The largest shape in a group sets the properties for the group.
  - Older CVAT (v2.5.2) COCO import supported only polygons and rectangles, so mask import requires a recent version.
  — [CVAT docs current](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/); [CVAT v2.5.2 docs](https://docs.cvat.ai/v2.5.2/docs/manual/advanced/formats/format-coco)
- **CVAT RLE performance:** a pull request reworked RLE encode/decode for mask import and export, with about a 7.5× faster import — [CVAT PR #8049](https://github.com/cvat-ai/cvat/pull/8049)
- **Label Studio predictions:**
  - Predictions are read-only. If "Show predictions to annotators" is enabled, they are copied into new annotations for editing.
  - Fields include `model_version`, `result[]` (`id`, `from_name`, `to_name`, `type`) and a `score` that "applies to the entire prediction".
  - Brush masks use the `BrushLabels` tag and must be RLE-encoded with `label_studio_converter.brush` helpers: `mask2rle`, `image2annotation(..., model_version, score)`.
  — [Label Studio predictions guide](https://labelstud.io/guide/predictions)
- **Label Studio export limits:** per a community thread, COCO and YOLO export do not handle BrushLabels; the suggested workaround is converting masks to polygons (lossy) — [Label Studio community](https://community.labelstud.io/t/how-to-export-segmentation-in-coco-yolo-format/191)
- **Third-party converter:** `prelabel` converts model boxes and masks to Label Studio brush-RLE predictions — [GitHub droyed/prelabel](https://github.com/droyed/prelabel)
- **Measured time savings:**
  - EPIC-KITCHENS VISOR, instance level: AI-assisted tools cut time from **50.5 s to 37.5 s per object** (~25% saving), with IoU agreement 89.92 → 90.11 — [arXiv 2209.13064](https://arxiv.org/pdf/2209.13064)
  - Industrial semantic segmentation (2026): pre-annotations saved **73–84% (avg 78%)** of labeling time, even with imperfect pre-annotations (mIoU 32.4%) — [arXiv 2606.19934](https://arxiv.org/html/2606.19934)
  - SAM-based semi-automatic tool: **60.28%** median speedup over manual — [arXiv 2601.01213](https://arxiv.org/pdf/2601.01213)
  - Prioritizing which instance masks to correct saved **up to 80%** of correction effort compared with frame-by-frame correction — [arXiv 2205.11563](https://arxiv.org/abs/2205.11563v1)
- **Pre-annotation bias:** annotation from scratch took about 1.7× longer than correcting pre-parsed data, but pre-annotation can bias annotators toward the model output — [arXiv 2306.09307](https://arxiv.org/pdf/2306.09307)
- **Hybrid recommendation:** Voxel51 recommends combining auto-labeling with targeted human expertise for specialized categories. Its headline "up to 95% of human-level performance" and "100,000× cheaper" are vendor figures. In the paper, auto labels cost 1.27 GPU-hours ($1.18) versus a modeled 6,703 h / $124k for humans — [Voxel51 blog](https://voxel51.com/blog/zero-shot-auto-labeling-rivals-human-performance); [arXiv 2506.02359](https://arxiv.org/html/2506.02359)

### Inferences
- **Practical loop for this project:**
  1. Run auto labels.
  2. Compute no-GT checks and a per-image suspicion score.
  3. Load into FiftyOne for triage: sort by suspicion, look at evaluation patches once GT exists.
  4. Push the worst N images, or the flagged segments, to CVAT (COCO 1.0 with masks) for correction.
  5. Export corrected labels as the new GT/training set.
  6. Re-run evaluation.
  Use CVAT over Label Studio if COCO-mask round-trip matters, because Label Studio's brush format does not export to COCO cleanly.
- **Correction-time metric:** log seconds per image (CVAT job time) for "correct auto labels" versus "label from scratch" on 3–5 matched images. Also count edits per image: masks deleted (FP), added (FN), reshaped. Edits per 100 objects is a direct, tool-agnostic quality metric.
- **Review priority order:**
  1. Images with high count error versus shelf-band expectations.
  2. Images with many low-score or overlapping segments.
  3. Rare conditions (uniqueness/representativeness).
  4. Random spot checks (about 5–10%), to avoid only ever seeing flagged cases.

### Gaps
- The SAM paper's assisted-manual timing (often cited as 34 s → 14 s per mask) was not retrieved from the text in this session, so it is unverified here.
- I found no primary-doc details on the Label Studio ML backend for SAM/SAM2 interactive prompting, or on CVAT's SAM2 interactor and auto-annotation configuration.
- I found no controlled study of correction time for dense retail-shelf instance masks specifically.

## 4. Export formats and gotchas (COCO RLE vs polygon, Label Studio brush RLE, CVAT)

### Takeaway
The safest interchange is COCO instances JSON with **compressed RLE** (`counts` as a string from `pycocotools.mask.encode` on a Fortran-ordered full-image uint8 mask) and **`iscrowd=0`**. Label Studio's brush RLE is a different, row-major, RGBA bit-packed format and is not interchangeable with COCO RLE. The current segments.json needs conversion: crop-relative uncompressed counts and xyxy bbox → full-image RLE and xywh.

### Cited Findings
- **pycocotools `annToRLE`:**
  - Polygon lists are converted with `frPyObjects` then `merge`d.
  - **Uncompressed RLE** (`counts` is a list) is converted with `frPyObjects`.
  - **Compressed RLE** (`counts` is a string) is used as is.
  — [coco.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/coco.py)
- **pycocotools `loadRes`** (detection/result files): "now only support compressed RLE format" for segmentation results. It computes `area` and `bbox` with `maskUtils.area` and `toBbox` and sets `iscrowd=0` — [coco.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/coco.py)
- **Crowd GTs are ignored in evaluation:** GT annotations with `iscrowd=1` are set to ignore by COCOeval — [cocoeval.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py)
- **COCO convention:** polygons for single objects (`iscrowd=0`), RLE for groups (`iscrowd=1`) — [CVAT COCO docs / search summary](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/); [Detectron issue #100](https://github.com/facebookresearch/Detectron/issues/100)
- **Loader support varies:** some loaders (e.g. a torchvision helper) accept only polygons or uncompressed RLE and ignore compressed RLE — [torchvision issue #8351](https://www.github.com/pytorch/vision/issues/8351)
- **Label Studio brush RLE** (`label_studio_sdk/converter/brush.py`):
  - `mask2rle` flattens the 2-D mask **row-major** (`ravel()`), repeats each pixel **4×** (RGBA), and bit-packs.
  - Header: 32-bit length, 5-bit word size (default 8), four 4-bit run-size fields (defaults 3, 4, 8, 16 bits).
  - Each run is a flag bit, a 2-bit size selector, a length, and an 8-bit value, padded to bytes.
  - `decode_rle` returns a W·H·4 buffer, reshaped to [H, W, 4], and alpha is taken.
  - This is not COCO's alternating column-major counts.
  — [brush.py source](https://raw.githubusercontent.com/HumanSignal/label-studio-sdk/master/src/label_studio_sdk/converter/brush.py)
- **CVAT:** imports COCO masks and maps `is_crowd` to mask versus polygon on export — [CVAT docs](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/)

### Inferences
- **Gotchas checklist for this repo's export (all derived from the sources above plus the codebase):**
  1. **Crop-relative RLE.** Decode each segment's `rle` into a `size=[h,w]` crop in column-major order, paste it at `bbox[0:2]` into an H×W zero canvas, then call `pycocotools.mask.encode(np.asfortranarray(canvas))`. If you skip this, masks land at (0,0) with the wrong size, or pycocotools errors because the counts sum ≠ H·W.
  2. **bbox format.** Convert xyxy to `[x, y, w, h]`. Recompute `area` from the full-image mask.
  3. **Compressed counts are bytes.** `counts` from `encode` is `bytes`; call `.decode('ascii')` before `json.dump`.
  4. **Ordering.** COCO RLE is column-major (Fortran). The repo's encoder uses `flatten(order="F")`, which is correct, but any converter must also decode with `order="F"`. Label Studio is row-major.
  5. **iscrowd.** Set `iscrowd=0` for every product even though the mask is RLE. With `iscrowd=1`, COCOeval ignores those GT objects, inflating metrics, and CVAT export treats them as merged groups.
  6. **Results file vs GT file.** For scoring auto labels against GT, the auto labels go in a results list `[{image_id, category_id, segmentation(compressed RLE), score}]`. `loadRes` rejects uncompressed RLE.
  7. **Polygons are lossy and may split.** Converting masks to polygons (needed for YOLO-seg, or Label Studio export) loses holes and thin parts, and can split one object into several polygons. Keep RLE as the source of truth and generate polygons only at the edge (e.g. `cv2.findContours` with a small simplification tolerance; FiftyOne's `tolerance` is typically 1–3 px).
  8. **Overlaps.** COCO instances can overlap. Tools that rasterize to a single label map (semantic or brush layers) will resolve overlaps arbitrarily, so dedupe or merge first.
- **Recommended format choices:**
  - CVAT round-trip: COCO 1.0 zip with `annotations/instances_default.json` (subset "default") and compressed RLE.
  - FiftyOne: `fo.Dataset.from_dir(dataset_type=fo.types.COCODetectionDataset, label_types="segmentations")` (API name from general FiftyOne knowledge, not verified this session).
  - Label Studio: a separate converter via `label_studio_sdk.converter.brush.mask2rle` per full-image mask.

### Gaps
- I did not confirm whether CVAT's COCO importer accepts **uncompressed** RLE (counts list) as well as compressed. Test with one image before a bulk import.
- Label Studio's current (2026) export support for BrushLabels to COCO RLE was not confirmed beyond the community thread. It may have changed.

## 5. Acceptance thresholds: "good enough to train" vs "needs review"

### Takeaway
No universal standard exists. Sourced reference points:
- SA-1B: 94% of masks with IoU > 0.9 after professional correction; filters of predicted IoU 0.88 and stability 0.95.
- Low auto-label confidence (about 0.2) maximized downstream mAP in Voxel51's study. Recall beats precision.
- Dense shelves are a known failure mode (SKU-110K SOTA AP about 0.49; Roboflow's qualitative retail failure).
So acceptance gates should be project-defined, measured on a fixed GT set, and focused on recall and count error.

### Cited Findings
- **SA-1B quality bar:** 94% of auto masks had IoU > 0.9 and 97% had IoU > 0.75 against professional corrections. Meta then released the masks without further human labeling — [SAM paper](https://ar5iv.labs.arxiv.org/html/2304.02643)
- **Voxel51 study:**
  - Confidence α = 0.2 gave the best auto-label recall in 11/11 dataset-model pairs and the best downstream mAP50 in 9/11. α = 0.8 gave the worst mAP50 in every row despite the highest precision.
  - Downstream YOLO11n mAP50, auto vs human: VOC .715 vs .756, COCO .460 vs .496, LVIS .059 vs .087, BDD .271 vs .434. The average gap was −0.067.
  — [arXiv 2506.02359](https://arxiv.org/html/2506.02359)
- **Roboflow rule of thumb:** if a model can label about 50% of a dataset accurately, the savings are meaningful. Dense retail coolers needed human labeling — [Roboflow blog](https://roboflow.com/blog/ai-vs-human-labeled-data)
- **Dense shelf reference:** SKU-110K best AP .492, AP.75 .556, counting MAE 14.5 objects per image (about 10% of a 147-object mean) — [arXiv 1904.00853](https://ar5iv.arxiv.org/html/1904.00853)
- **Annotator agreement:** in VISOR, manual and AI-assisted human masks agreed at about 90 IoU, which sets a realistic ceiling for mask IoU between any two "correct" labelings — [arXiv 2209.13064](https://arxiv.org/pdf/2209.13064)

### Inferences
Proposed gates for this project, derived from the sourced reference points above (not an external standard). Calibrate after the first GT round:

| Gate | Metric on fixed GT set (≥ 20 diverse shelf images) | PASS (use for training, spot-check only) | REVIEW (correct flagged images) | FAIL (fix pipeline/prompt first) |
|---|---|---|---|---|
| Find products | Recall @ IoU 0.5 | ≥ 0.95 | 0.85–0.95 | < 0.85 |
| No junk | Precision @ IoU 0.5 | ≥ 0.90 | 0.80–0.90 | < 0.80 |
| Mask tightness | Mean IoU of matched pairs / AP75 | ≥ 0.85 mIoU (VISOR inter-human ≈ 0.90) | 0.75–0.85 | < 0.75 |
| Count | Per-image relative count error, median | ≤ 5% | 5–10% (SKU-110K SOTA ≈ 10%) | > 10% |
| Duplicates | Duplicate rate | ≤ 2% | 2–5% | > 5% |
| Fragments/merges | Fragment + merge rate | ≤ 3% | 3–8% | > 8% |
| Overall | COCO mask AP@[.5:.95] with maxDets ≥ 300 | track as the trend metric; compare against SKU-110K box AP ≈ 0.49 as a "hard dense scene" reference | — | — |

- **Image-level rule:** an image goes to human review if any no-GT check fires: count deviates > 10% from the shelf-band expectation, more than 3 overlapping pairs with IoM > 0.5, any mask > 2% of the image area, or many segments with score < 0.3. Also include a random 5–10% sample.
- **Confidence threshold:** keep it low (recall-first, per the Voxel51 finding). Remove false positives with geometric and shelf-band checks rather than with a high score threshold.
- **Done definition per iteration:** one script (`eval_autolabel.py --gt gt_coco.json --pred segments_dir`) prints the gate table and saves FiftyOne evaluation patches. A run is "done" when every gate is PASS or REVIEW and the REVIEW images have been exported to CVAT. This answers "what do I do after setup/test": run eval, read the gate table, then fix the pipeline (FAIL) or send to review (REVIEW).

### Gaps
- I found no published industry acceptance thresholds specific to auto-labeled instance masks (e.g. "recall ≥ X to train"). The table above is inference anchored on SAM, Voxel51, SKU-110K and VISOR numbers.
- No source quantified how much label noise in dense-shelf masks degrades downstream instance-segmentation training.
