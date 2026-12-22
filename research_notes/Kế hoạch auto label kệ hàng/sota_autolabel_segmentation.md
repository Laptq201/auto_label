# SOTA auto-labeling for instance segmentation on dense retail shelves (vs. current SAM3 text-prompt pipeline) — research notes, 2026-12-22

Scope note: current code was read-only inspected. `pipeline/segment_text.py` runs ONE text prompt (default `"box"`) on the WHOLE image via `Sam3Processor`/`Sam3Model`, `post_process_instance_segmentation(threshold=0.3, mask_threshold=0.5)`, drops masks < 200 px, then optionally merges fragments with union-find when IoU > 0.3 OR IoM > 0.6 (`merge_masks`, lines 61–97). `shelf/shelf_segment.py` does the same single-pass call with `"shelf"` and turns thin strips into polylines. No tiling, no exemplar/box prompts, no multi-prompt ensemble, no NMS/score-aware dedup, no evaluation against GT, no distillation/self-training.

## Q1. How do current auto-label pipelines work, and which steps does the current approach lack?

### Takeaway
SOTA auto-label pipelines are "detector/grounder → (SAHI-style slicing for small dense objects) → box-prompted SAM refinement → dedup/threshold tuning on a few images → human review → distill into a fast detector". The current pipeline has only the first step (SAM3 text prompt, single pass) plus an ad-hoc fragment merge; it lacks tiling, exemplar/visual prompts, prompt/threshold calibration on labeled samples, score-aware dedup, and the distill/self-train loop.

### Cited Findings
- **SAM 3** (Meta, arXiv 2511.16719, v1 20 Nov 2025, v2 28 Mar 2026): Promptable Concept Segmentation from short noun phrases, image exemplars, or both; returns masks + IDs for all matching instances; detector + presence head decoupling recognition from localization — [arXiv abs](https://arxiv.org/abs/2511.16719)
- SAM 3 SA-Co/Gold cgF1 54.1 vs OWLv2★ 24.6, DINO-X 21.3, Gemini 2.5 13.0, humans 72.8; LVIS mask AP 48.5 in Table 1 (text says 48.8 — internal inconsistency) — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- SAM 3 exemplar prompts (1 exemplar, COCO AP+): text-only 58.8 → image-only 76.8 → text+image 78.1; reported +18.3 over T-Rex2 on COCO, +10.3 LVIS, +20.5 ODinW13. Interactive PCS: after 3 exemplar clicks +21.6 cgF1 over text-only; gains plateau after ~4 clicks "as exemplars cannot fix poor-quality masks" — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- SAM 3 few-shot: RF100-VL zero-shot AP 15.2 → 36.5 with 10-shot fine-tune; ODinW13 61.0 → 71.8 — shows large gain from small in-domain data — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- SAM 3 ablation: AI verifiers (exhaustivity + mask verifiers) lift SA-Co/Gold from 54.0 to 62.3 cgF1 — i.e., a verification step after the detector is worth ~+8 cgF1 — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- SAM 3 Agent (SAM3 as a tool of an MLLM): ReasonSeg gIoU 77.0 val / 74.0 test with Gemini 2.5 Pro (prior best 65.0/61.3) — useful for complex referring prompts, not for dense counting — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719); notebook `sam3_agent.ipynb` — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- Official repo has batched image inference notebook, fine-tuning (`README_TRAIN.md`, `[train]` extra); SAM 3.1 "Object Multiplex" released 27 Mar 2026 (faster multi-object video tracking) — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- HF transformers SAM3 supports exemplar boxes: `input_boxes=[[box_xyxy,...]]`, `input_boxes_labels=[[1,...]]` (1 = positive, 0 = negative region to exclude), alone or combined with text, and batched mixed prompts per image; docs examples use `threshold=0.5, mask_threshold=0.5` — [HF SAM3 docs](https://huggingface.co/docs/transformers/main/en/model_doc/sam3)
- **Grounded-SAM-2** (IDEA-Research): Grounding DINO / GD 1.5/1.6 / DINO-X / Florence-2 → boxes → SAM 2 box prompts; SAHI slice inference supported only with Grounding DINO 1.5 (`WITH_SLICE_INFERENCE=True`), "for high-resolution images with dense small objects"; Florence-2 `<DENSE_REGION_CAPTION>` cascade auto-label; last update 2025-04-20; no SAM 3 integration listed — [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2)
- **Roboflow Auto Label** with SAM 3 (Nov 2025): prompts + per-prompt confidence thresholds are tested on a few images before running the batch — [Roboflow changelog](https://docs.roboflow.com/reference/changelog/changelog/november-2025/auto-label-data-with-sam-3); also offers Gemini/GPT as labelers — [Roboflow Auto Label](https://roboflow.com/auto-label); multi-model segmentation auto-labeling via Workflows — [Roboflow blog](https://roboflow.com/blog/multi-model-auto-labeling-for-segmentation)
- **Autodistill**: `autodistill-sam3` base model (GPU only, weights via Roboflow API key) labels data, then trains a target model (distillation) — [autodistill-sam3](https://github.com/autodistill/autodistill-sam3)
- **YOLOE** (ICCV 2025, arXiv 2503.07465): one real-time model for detection+segmentation with text, visual (SAVPE) and prompt-free modes; YOLOE-v8-S +3.5 AP over YOLO-Worldv2-S on LVIS at ~1/3 training cost, 1.4× faster on T4; YOLOE-v8-L +3.3 APr over T-Rex2 in visual-prompt mode — [YOLOE paper](https://arxiv.org/html/2503.07465v2). YOLOE-26 (Jan/Feb 2026): NMS-free open-vocab instance segmentation — [arXiv 2602.00168](https://arxiv.org/html/2602.00168); [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe)
- **T-Rex2 / DINO-X** (IDEA): text + visual-exemplar prompts; counting evaluated with 3 exemplar boxes per image; DINO-X adds masks — [T-Rex2 ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04804.pdf); [DINO-X](https://arxiv.org/html/2411.14347v1). T-Rex paper shows a qualitative retail figure — [T-Rex](https://arxiv.org/html/2311.13596v1)
- **SAHI**: slicing + merge (postprocess types GREEDYNMM, NMM, NMS, LSNMS; example 512×512 slices, 0.2 overlap); paper reports up to +6.8/+5.1/+5.3 AP (FCOS/VFNet/TOOD) from sliced inference, +12.7/+13.4/+14.5 with slicing-aided fine-tuning (VisDrone, xView) — [SAHI repo](https://github.com/obss/sahi); [SAHI docs](https://obss.github.io/sahi/)

### Inferences
- Missing steps, ranked by expected payoff for SKU110K-style shelves:
  1. **Tiling (SAHI-style) for SAM3** — removes the 200-query cap per pass and restores resolution (see Q2). Must add cross-tile merge (GREEDYNMM with IoS metric, or mask-IoU NMS) and an optional full-image pass for large objects.
  2. **Exemplar prompts** — pick 1–3 good product masks (from text pass, highest score) and re-run with `input_boxes` (+ text); negative boxes for price tags / shelf edges. Paper evidence: +18–20 AP over text-only on COCO.
  3. **Calibration on a small labeled set** — choose prompt ("product", "box", "bottle", "package"…) and `threshold` per prompt by measuring AP/recall on ~20–50 hand-checked images (Roboflow does per-prompt threshold preview). Current code fixes threshold 0.3 without measurement.
  4. **Multi-prompt ensemble + class-agnostic dedup** — union of prompts, then mask-NMS.
  5. **Verification step** — cheap filters (aspect ratio, shelf-band consistency, area vs. median product size in band) or an MLLM/classifier verifier, analogous to SAM3's EV/MV verifiers (+8 cgF1).
  6. **Distill + self-train** — train YOLOE/YOLO-seg/RF-DETR-seg on auto labels, re-label, review disagreements; or fine-tune SAM3 itself on 10-shot data (RF100-VL 15.2 → 36.5 AP).
- Box-prompted SAM refinement is the standard trick to fix bad masks from a detector: SKU110K-trained detector boxes → SAM (2/3 PVS) box prompts → masks. This gives one mask per box by construction, eliminating fragmentation.

### Gaps
- No public Label Studio ML backend for SAM 3 found in searches (Label Studio has SAM/SAM2 backends historically; not verified for SAM3).
- No absolute numbers for YOLOE visual-prompt LVIS AP retrieved.
- Grounding DINO box/text threshold defaults not stated in Grounded-SAM-2 README.

## Q2. SAM3 on dense / small objects and retail shelves: failure modes and remedies

### Takeaway
SAM3 has a hard architectural cap of 200 object queries per forward pass and runs at 1008 px; SKU110K averages 147.4 objects per image (many images far more), and images are multi-megapixel — so single-pass whole-image inference on shelves is structurally capped and resolution-starved. No published SAM3 result on SKU110K exists; the only published tiled-SAM3 work (TileSAM3, Oct 2026) confirms tiling to bypass the cap.

### Cited Findings
- "By default, we use Q=200 object queries" (Appendix C.2) — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719); HF config `Sam3DETRDecoderConfig(num_queries=200)` — [HF SAM3 docs](https://huggingface.co/docs/transformers/main/en/model_doc/sam3)
- Model resolution: `image_size=1008`, patch 14; "Custom resolutions may degrade accuracy. The model is meant to be used at 1008px resolution." — [HF SAM3 docs](https://huggingface.co/docs/transformers/main/en/model_doc/sam3)
- Inference score = presence score × object score; IoM used to detect overlapping instances; paper notes "limitations of IoU-based matching in crowded scenes with highly overlapping objects" (video section) — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- SAM 3 limitations: "struggles to generalize to fine-grained out-of-domain concepts"; "constrained to simple noun phrase prompts"; can "quickly adapt to new concepts and visual domains" when fine-tuned on small human-annotated data; in-domain synthetic data closed the gap on SA-Co/Gold Wiki-Food&Drink subset — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- Training data deliberately mined "images with very small objects" and "crowded scenes with high object counts" — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- Speed: 30 ms per image with 100+ objects on H200 — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- Counting: CountBench MAE 0.12 / 93.8% acc; PixMo-Count MAE 0.21 / 86.2% (Molmo-72B better there) — these are low-count benchmarks, not shelf density — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- **TileSAM3** (arXiv 2610.39195, 29 Oct 2026): hierarchical tiling + per-tile SAM3 + post-processing "extended SAM3's detection cap" and improved effective resolution for small droplets; AP 0.57 vs 0.088 for thresholding on a low-quality droplet set — [arXiv abs](https://arxiv.org/abs/2610.39195v1)
- SKU-110K: 11,762 images, 147.4 objects/image avg, 110,712 categories — [SKU-110K paper, CVPR 2019](https://arxiv.org/pdf/1904.00853)
- Analogous DETR-style cap: RF-DETR-Seg + SAHI on dense tiles still misses instances and is slow at 1900–2200 px (user issue) — [rf-detr issue #780](https://github.com/roboflow/rf-detr/issues/780)

### Inferences
- Arithmetic: a 3000-px-wide shelf photo is downscaled ~3× to 1008 px, so a 60-px-wide product becomes ~20 px ≈ 1.4 ViT patches (14 px). This plausibly explains missed tiny items, fragmented masks (low-res mask decoding on small objects), and merged neighbors.
- With ≥147 objects/image average, the 200-query cap is near-saturated on typical SKU110K images and exceeded on dense ones; detections beyond the cap are silently lost, and remaining queries are partly consumed by fragments (3–4 parts/object observed in this project) — the effective cap becomes ~50–70 objects. Tiling so each tile has ≤ ~80–100 objects is the direct remedy.
- Fragmentation remedy hierarchy: (a) tile so objects are larger; (b) exemplar box prompt of a whole product so the concept is "whole package" not "box face/label"; (c) mask→box→SAM3/SAM2 PVS box-prompt re-segmentation to get one whole mask per object; (d) only then post-hoc fragment merging.
- Shelf-band heuristics in `shelf/` are a good prior for tiling: tile per shelf band (with vertical overlap) instead of a blind grid, and use per-band median product height to reject over-merged/fragment masks.
- Prompt choice "box" is risky on shelves (matches carton faces, shelf boxes, price-tag boxes); evaluate "product", "package", "bottle", "item on shelf" on labeled samples.

### Gaps
- No published quantitative SAM3 result on SKU110K or any retail shelf benchmark found (searched Dec 2026).
- TileSAM3 tile size/overlap/merge details not retrieved (only abstract).
- Whether HF `post_process_instance_segmentation` applies any NMS was not confirmed from docs.

## Q3. Dense retail detection SOTA on SKU110K and datasets for evaluation

### Takeaway
SKU110K box AP (0.5:0.95) has saturated around 58–61: original 2019 method 49.2 AP, Cascade-RCNN-style DenseDet 58.7, YOLOv8s ~58.7, RT-DETR-R18 ~58.2, best self-reported 60.9 (2025). SKU110K has boxes only; for mask evaluation use UMRetail (has instance masks, hyper-dense shelves) or MVTec D2S, or build a small hand-masked SKU110K subset.

### Cited Findings
- SKU-110K original (Goldman et al., CVPR 2019) Table 3: Full approach (Soft-IoU + EM-Merger) AP .492, AP.75 .556, AR300 .554, MAE 14.52, RMSE 23.99; RetinaNet AP .455 (MAE 16.58); Faster-RCNN AP .045; YOLO9000opt .094 — standard NMS-based detectors fail from overlapping duplicate boxes in packed scenes — [SKU-110K paper](https://arxiv.org/pdf/1904.00853)
- Media-Smart SKU110K-DenseDet: 58.7 mAP, AP50 92.9, AP75 67.3 (Test Set 1) — [GitHub](https://github.com/Media-Smart/SKU110K-DenseDet)
- DBA-YOLO (2025): 58.8 mAP / 90.6 AP50 / 67.6 AP75; baselines YOLOv8s 58.7, RT-DETR-R18 58.2 — [MDPI J. Imaging 2025](https://www.mdpi.com/2313-433X/11/10/345)
- Cheapconv (2025, J. Real-Time Image Processing): claims 60.9 AP box 50:95, "new SOTA" (competitor numbers copied from papers, not re-run) — [Springer](https://link.springer.com/article/10.1007/s11554-025-01779-8)
- Co-training semi-supervised Faster R-CNN + YOLO on densely packed retail images (2025) — [arXiv 2509.09750](https://arxiv.org/pdf/2509.09750); semi-supervised dense retail detection (CVPR 2021 workshop, Trax) — [PDF](https://trax-geometry.s3.amazonaws.com/cvpr_challenge/cvpr2021/Semi_supervised_Learning_for_Dense_Object_Detection_in_Retail_Scenes+-+Workshop+version.pdf)
- SKU110K available as Ultralytics YOLO dataset config (8,219 train / 588 val / 2,936 test) — [Ultralytics docs](https://github.com/ultralytics/ultralytics/blob/main/docs/en/datasets/detect/sku-110k.md)
- Self-reported YOLO11 SKU110K model claims SAHI 3×3 gives +48% recall vs single pass (single test image; unverified) — [HF model card](https://huggingface.co/taha201201/shelf-pulse-ai)
- **UMRetail**: 17,697 images, 3,812 product types, instance masks + boxes + vacancy labels + hierarchical descriptions, human-verified, "hyper-dense shelves" — [MPU listing](https://research.mpu.edu.mo/en/publications/umretail-a-unified-multimodal-dataset-for-hyper-dense-shelves-in-/) (page 403 on fetch; details from search snippet)
- **MVTec D2S** (ECCV 2018): densely segmented supermarket dataset, pixel-wise instance masks, 60 categories (but turntable/checkout-like scenes, not shelves) — [D2S paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/Patrick_Follmann_D2S_Densely_Segmented_ECCV_2018_paper.pdf)
- Unitail (2022): shelf detection/text/matching benchmark; notes masks "are not cost-friendly" so shelf datasets mostly use boxes (it uses quadrilaterals) — [Unitail](https://arxiv.org/pdf/2204.00298)
- RP2K: large retail product classification dataset (crops, not masks) — [arXiv 2006.12634](https://arxiv.org/pdf/2006.12634)

### Inferences
- A practical evaluation protocol: use SKU110K test boxes as GT for *instance recall/precision* of auto-labels (mask → bbox, IoU ≥ 0.5, AP50:95, plus count MAE like the original paper); use UMRetail (if downloadable) or ~30 hand-masked shelf images for mask quality (mask AP / boundary IoU).
- A strong hybrid: a SKU110K-trained detector (~58–60 AP, ~91–93 AP50) for *which/where* + SAM3/SAM2 box-prompted masks for *shape*. This likely beats zero-shot SAM3 text prompting on recall in dense shelves, since the detector has no 200-query issue at its native settings and is trained in-domain.
- Distillation target: YOLO-seg / YOLOE / RT-DETR-class models already reach ~58 AP on SKU110K boxes, so distilling auto-labels into them is realistic.

### Gaps
- No Papers-with-Code-style unified leaderboard for SKU110K in 2025–2026 retrieved; numbers are self-reported across papers with possibly different splits.
- Locount, RPC, Grocery Shelves (Varol) stats were not retrieved; to my knowledge they are box/classification datasets, not masks (unverified here).
- UMRetail license/download availability not verified.

## Q4. Best practices for merging fragmented masks and deduplicating instances

### Takeaway
Use score-aware, size-aware greedy merging (SAHI GREEDYNMM with IoS) rather than transitive union-find, gate merges with geometric priors (combined box must look like one product, stay inside one shelf band), and prefer prevention (tiling, exemplars, box-prompt re-segmentation) over post-hoc merging. Packed scenes specifically break plain NMS (SKU110K paper).

### Cited Findings
- SAHI merges predictions across slices with GREEDYNMM / NMM / NMS / LSNMS — [SAHI repo](https://github.com/obss/sahi)
- SKU110K paper: in packed scenes, standard NMS leaves overlapping/duplicate detections; they propose Soft-IoU score (predicted IoU with GT) and EM-Merger (detections → Mixture of Gaussians → EM clustering) to filter/merge/split overlaps; EM-Merger raises AP .413 → .482 and with Soft-IoU to .492, MAE 24.96 → 14.52 — [SKU-110K paper](https://arxiv.org/pdf/1904.00853)
- SAM 3 itself uses IoM to detect overlapping instances and multiplies presence × object score — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)
- SAM 3 exemplar plateau: exemplars cannot fix poor-quality masks — mask quality must come from PVS refinement — [SAM 3 paper HTML](https://arxiv.org/html/2511.16719)

### Inferences
- Current `merge_masks` uses union-find with OR(IoU>0.3, IoM>0.6). Risks: (1) transitivity — A~B and B~C merges A,B,C even if A and C are separate neighboring products (chain merging on tightly packed shelves); (2) IoM>0.6 merges a small fragment into a *neighbor* when masks overlap slightly at the boundary; (3) no score ordering; (4) no check that the merged result has plausible product shape/size.
- Recommended merge procedure:
  1. Sort by score; greedy: each kept "anchor" absorbs fragments with IoS (intersection / smaller area) ≥ ~0.7–0.8 *and* whose union bbox stays ≤ ~1.3× the per-shelf-band median product size; no transitive chaining.
  2. Fragments that are *adjacent but not overlapping* (3–4 vertical parts of one package) need a different test: union-bbox aspect/size close to band median + shared vertical edge alignment; or simply re-prompt SAM3/SAM2 with the union box and accept if the new single mask covers ≥ ~90% of the fragments.
  3. Final class-agnostic mask-NMS (mask IoU ≥ 0.5) across prompts/tiles.
  4. Constrain to shelf bands: a product mask should not span two bands.
- Tile-boundary dedup: drop masks touching an interior tile border when another tile contains the object fully (keep "center-most" copy), then GREEDYNMM on IoS.
- All thresholds above are starting points; they need tuning against a labeled set (count MAE and AP), which the project currently lacks.

### Gaps
- No primary source found specifically benchmarking mask-fragment merging strategies for SAM-family outputs; recommendations above are engineering inferences.
- Matrix-NMS / mask-WBF comparisons for dense retail not retrieved.
