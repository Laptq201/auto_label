# Recognition / semantic labeling of class-agnostic shelf segments (state as of Dec 2026)

Context read: `recog/plan.md`, `recog/recog_bench.py`, `recog/make_manifest.py`. Current PoC = 24 instances (8 normal / 8 small / 8 ambiguous incl. 4 Vinamilk cartons), one probe format (crop with 25% margin + red box), a 5-way label set `bottle|can|box|product|unknown`, the VLM returns its confidence as a word (`high|medium|low`), Qwen3-VL-4B fp16 or NF4 on T4, VLX-Seek through `probe.detect`. Decision rules A/B/C are fixed in advance.

## Q1. Which recognition approaches are strongest for shelf products (VLM prompting, visual prompting, embedding retrieval, few-/zero-shot, clustering unknowns)?

### Takeaway
For **category** labels (bottle/can/carton…), a small VLM with a region prompt is enough. For **product identity (SKU)**, the primary evidence favors **embedding retrieval against a gallery (k-NN / prototypes), with a VLM/OCR reranker on top**. Zero-shot text prompting is far weaker. Unknown segments should be **clustered in embedding space and sent for human naming**, not rejected. The current PoC tests only the VLM-prompting branch, with a single visual-prompt format.

### Cited Findings
- **Zero-shot text vs visual prototypes on retail products (MIMEX, 28 classes, 4,920 test images).** CLIP zero-shot with text prompts reaches only 44.4–49.0% top-1. BLIP-2 captions as prompts reach 55.2–56.8%. CLIP image-embedding class-mean prototypes reach **91.7%**, k-NN (k=11) **93.9%**, 10-shot prototypes **84.1%**, 50-shot **89.9%**. DINOv2 alone 84.0%; CLIP+DINOv2 ensemble 92.2%. The authors call VLM zero-shot fine-grained performance "unsatisfactory". — [MIMEX, arXiv 2409.14963](https://arxiv.org/html/2409.14963v1)
- **190 open-source VLM encoders, zero-shot, grocery SKU retrieval (GroceryVision MPR, ICPR 2026).** The best models reach **94.5% Recall@5**, but Recall@1 is **17.5 points lower**: contrastive embeddings separate categories well but rank near-identical SKUs poorly. Filtered pre-training data beats raw web data by up to 16.6% accuracy, which matters more than doubling parameters. MobileCLIP-B (150M) beats some 351M models. — [Maminta & Atienza, arXiv 2605.18029](https://arxiv.org/abs/2605.18029)
- **Retrieve-then-rerank.** PRISM takes the top-35 gallery candidates from SigLIP, then reranks them with pixel-level local matching. Top-1 is 0.4279, against 0.3675 for the best non-SigLIP baseline (LongCLIP), and about +4.2 points over SigLIP alone. — [PRISM, arXiv 2509.14985](https://arxiv.org/html/2509.14985v1)
- **Two-stage retail pipeline** (localize, then fine-grained classify). DINOv2/DINOv3 are used for global and local features when bridging the catalog-to-real gap. — [arXiv 2607.09888](https://arxiv.org/pdf/2607.09888) (snippet only; not read in full)
- **DINOv3 vs SigLIP on instance-level matching.** DINOv3 mAP@1k 0.4298 vs SigLIP 0.4048 (the table names SigLIP, not SigLIP2). — [Patch-wise Retrieval, arXiv 2512.12610](https://arxiv.org/pdf/2512.12610) (snippet only)
- **Qwen3-VL-2B/4B use SigLIP2-Large (300M) as the vision encoder.** The report covers dense 2B/4B/8B/32B models and 30B-A3B/235B-A22B MoE models. — [Qwen3-VL Technical Report, arXiv 2511.21631](https://arxiv.org/pdf/2511.21631)
- **Visual prompting (marking the region vs cropping).** A red circle drawn on the full image steers CLIP to the region while keeping context, and beat cropping for zero-shot referring-expression comprehension. — [Shtedritski et al., arXiv 2304.06712](https://arxiv.org/pdf/2304.06712)
- **Fine-grained visual prompting.** Coarse marks (box, circle) underperform because they include background pixels. **Blurring outside the target mask** ("Blur Reverse Mask") worked best: +3.0–4.6 points on average over prior visual-prompting methods, up to +12.5 on RefCOCO+ testA. — [FGVP, arXiv 2306.04356](https://arxiv.org/abs/2306.04356)
- **Set-of-Mark.** Overlaying numbered marks, masks or boxes lets the model name a region instead of outputting coordinates. GPT-4V with SoM, zero-shot, beat fully fine-tuned referring-segmentation SOTA on RefCOCOg. — [SoM, arXiv 2310.11441](https://arxiv.org/abs/2310.11441); code [github.com/microsoft/SoM](https://github.com/microsoft/SoM)
- **Marker fragility.** On visually prompted benchmarks, changing the marker color from red to blue can completely reorder a model leaderboard. Slightly enlarging the marker lifts InternVL3-8B to the level of Gemini 2.5 Pro. JPEG compression level also shifts rankings. These effects are much larger than on ordinary VLM benchmarks. VPBench uses 16 marker variants to counter this. — [Feng et al., "Visually Prompted Benchmarks Are Surprisingly Fragile", arXiv 2512.17875](https://arxiv.org/abs/2512.17875)
- **Small objects.** MLLM accuracy depends strongly on the size of the visual subject, and an intervention study suggests the effect is causal. Models "know where to look" even when they answer wrong, and training-free attention-guided cropping improves small-detail accuracy (ICLR 2025). — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Discovering unknown SKUs.** An open-world detector plus semi-supervised contrastive clustering reaches **94.7% purity** over 942 unknown samples (general objects, not retail). — [Springer 2025](https://link.springer.com/article/10.1007/s44443-025-00329-3)
- A Univ. Twente thesis groups identical shelf products with OPTICS and agglomerative clustering. — [Huang MSc thesis](https://essay.utwente.nl/fileshare/file/107957/Huang_MA_EEMCS.pdf)
- Industry patents describe flagging unseen packaged goods (CPGs) for human audit, and clustering facings by location and image candidates. — [USPTO 12374090](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12374090)
- Older open-set grocery work treats all SKUs as unknown at training time and uses metric learning. — [SCITEPRESS 2021](https://www.scitepress.org/Papers/2021/103223/103223.pdf)

### Inferences
- **Gap 1 in the current PoC: no retrieval path.** The research reports roughly 45–57% (zero-shot text) vs 84–94% (visual prototypes / k-NN) on fine-grained retail. That points to a three-layer recognition design:
  1. VLM for coarse category, objectness and readable text;
  2. SigLIP2 / DINOv3 embedding plus a k-NN gallery for SKU identity;
  3. clustering of unmatched embeddings (HDBSCAN/agglomerative), with a human naming each cluster once.

  This follows the principle that "unknown" ≠ "invalid": an unknown segment becomes a cluster that waits for a name.
- **Gap 2: the label set is too coarse to test "product identity".** `bottle|can|box|product|unknown` only measures package shape. The eval sheet should record at least 3 levels: `objectness`, `package_type`, `brand/SKU if readable`.
- **Gap 3: only one visual-prompt format.** The red box is coarse (FGVP) and fragile (VPBench). The cheap fix is to run 3 probe variants per instance — (a) red box on context crop, (b) tight crop without a mark, (c) mask overlay or blur-outside-mask (the project already has SAM3 masks) — and report the spread between variants as a robustness metric.
- **Gap 4: small stratum.** Small objects are a known weakness. The probe for small segments should upscale the crop so the target covers ≥ ~30–50% of the image (my heuristic; no source gives a fixed number).
- The PoC is unfair to VLX in one respect: VLX is a box-accept detector, so its "label" is a side product. Measuring only label accuracy without measuring objectness separately makes the comparison asymmetric.

### Gaps
- I found no published numbers for Qwen3-VL / InternVL / Gemma / Molmo / Florence-2 on **shelf SKU recognition** specifically. The 2605.18029 paper covers encoders, but I did not read which VLM families top its tables.
- I did not find a direct DINOv3 vs SigLIP2 comparison on retail-product retrieval. The only comparison found is general instance matching with SigLIP v1.
- I did not find a head-to-head study of red box vs crop vs mask overlay for **generative** MLLMs on product recognition. The evidence (red circle, FGVP) comes from CLIP-style zero-shot referring.

## Q2. Objectness verification: how do pipelines decide whether a segment is a whole object, a part, a group, or background?

### Takeaway
Use cheap signals in layers: mask-quality scores from SAM (predicted IoU, stability), geometric rules (aspect ratio, area relative to neighbors, overlap/containment), and embedding similarity to neighboring facings. Ask the VLM verifier only on the uncertain residue. None of these signals should delete a segment; they only set the `instance_integrity` tag.

### Cited Findings
- The original SAM automatic mask generator filters on **pred_iou_thresh = 0.88** (the model's own estimate of mask quality) and **stability_score_thresh = 0.95**. The stability score measures how much the mask changes when the binarization cutoff shifts by an offset (1.0). Box NMS is 0.7. SAM 2 lowers pred_iou_thresh to **0.8** and keeps stability at 0.95. — [SAM automatic_mask_generator.py (HF mirror)](https://huggingface.co/spaces/VTechAI/Segment-Anything/blob/9003ca5750fe1557ca5b9af617e99aaa476c9741/segment_anything/automatic_mask_generator.py); [SAM2 automatic_mask_generator.py (HF mirror)](https://huggingface.co/spaces/bla/EdgeTAM/blob/main/sam2/automatic_mask_generator.py)
- Patents on open-set packaged-goods (CPG) recognition note that **unknown-product detection adds two new error types** on top of classification error. The design flags unknowns for human labeling and retrains once enough examples accumulate. — [USPTO 10062008](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10062008)

### Inferences
- `instance_integrity` (single/part/multiple) is the variable most needed for the carton failure case: VLX accepted only 0/36 and 2/37 cartons, per plan.md. Suggested layered verification, cheapest first:
  1. SAM3 score / stability;
  2. geometry: the segment is fully contained in another segment → candidate `object_part`; area much larger than the median of its row with a repeating texture → candidate `multiple_objects`;
  3. self-similarity: split the segment into a grid and compare DINO patch embeddings, where a periodic pattern suggests a group of identical products;
  4. VLM verifier with the probe, only for the residue.

  This is a design recommendation, not a published, benchmarked pipeline.
- Separating the questions — "is this one complete object?" vs "what is it?" — is already in plan.md and fits the FGVP/SoM evidence. It still needs its own GT column in `eval_sheet.csv`, so objectness errors don't get mixed into label errors.

### Gaps
- I found no paper that quantifies the accuracy of a VLM as an objectness verifier (part / group / whole) on shelf images.
- I did not find recommended SAM3 thresholds for shelf scenes. The 0.88/0.95 defaults come from SAM1/2 on natural images.

## Q3. How to measure recognition quality cheaply: sample size, blind GT, metrics, latency/VRAM on a T4

### Takeaway
With n=24 (and 8 per stratum), the 95% confidence interval on accuracy is about ±19 points overall and ±29 per stratum. That only detects very large, one-sided differences. The paired comparison (McNemar / sign test) must be planned in advance. Measure accuracy **and** confident-wrong rate, abstention rate, and calibration (risk–coverage). On the T4: no bf16, no FlashAttention-2; NF4 roughly halves VRAM but makes tokens slower.

### Cited Findings
- Qwen3-VL-4B-Instruct model card: BF16 weights, 4B params; it recommends `attn_implementation="flash_attention_2"` and `dtype=torch.bfloat16`, with transformers built from source / ≥4.57. — [HF model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- FlashAttention-2 supports Ampere/Ada/Hopper GPUs. The T4 (Turing, sm75) is not on that list, so the T4 needs `sdpa`/`eager` and fp16. — [Dao-AILab/flash-attention README](https://github.com/Dao-AILab/flash-attention)
- **Measured, Qwen3-VL-2B-Instruct (not on a T4).** bitsandbytes INT4 on the LLM cuts peak VRAM from **4.06 GB to 2.13 GB**, but median time per output token rises from **111.1 ms to 173.1 ms** (+56%). AWQ does not show that slowdown, so it comes from the bnb path. — [arXiv 2607.08029 (Jetson Orin)](https://arxiv.org/pdf/2607.08029)
- The same paper: INT4 on the LLM sharply cuts VRAM but slows token generation through dequantization overhead. Dense backbones tolerate INT4 worse than MoE. — [arXiv 2607.08029 abstract](https://arxiv.org/abs/2607.08029)
- Qwen3-VL-4B VRAM estimate (calculator, not measured): about **9.7 GB at FP16** and about **2.4 GB at INT4** for weights. — [Spheron GPU guide](https://www.spheron.network/tools/gpu-recommender/Qwen/Qwen3-VL-4B-Instruct/) (vendor estimate)
- An unverified blog post claims 4–6 GB and about 6–15 tok/s for 4B at 4-bit on an RTX 3060/4060, with no method given. — [Codersera](https://codersera.com/blog/run-qwen3-vl-4b-locally-with-transformers/) (low reliability)
- Benchmark choices (marker color, JPEG level, dataset size) can flip model rankings on visually prompted tasks. — [arXiv 2512.17875](https://arxiv.org/abs/2512.17875)
- Statistics methods: Wilson score interval — [Wikipedia: Binomial proportion CI](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval); McNemar test for paired classifiers on the same items — [Wikipedia: McNemar's test](https://en.wikipedia.org/wiki/McNemar%27s_test)

### My own calculations (Wilson 95% CI; exact two-sided sign test)
| n | observed | 95% CI |
|---|---|---|
| 8 (one stratum) | 4/8 = 50% | 21.5%–78.5% |
| 8 | 6/8 = 75% | 40.9%–92.9% |
| 24 | 12/24 = 50% | 31.4%–68.6% |
| 24 | 19/24 = 79% | 59.5%–90.8% |
| 24 | 2/24 hallucination = 8% | 2.3%–25.8% |
| 100 | 80% | 71.1%–86.7% |
| 200 | 80% | 73.9%–85.0% |
| 400 | 80% | 75.8%–83.6% |
| 200 | 10/200 confident-wrong = 5% | 2.7%–9.0% |

- **Paired comparison of 2 models on the same 24 items (exact McNemar).** Only the discordant items count. 6–0 gives p=0.031; 8–1 gives p=0.039. But 5–0 gives p=0.063, 7–1 gives p=0.070, and 10–3 gives p=0.092, all not significant. So one model must win ≥6 discordant items with no losses, or ≥8 to 1.
- **Required paired sample size** (Connor-style approximation, α=0.05, power 0.8):
  - 15-point difference with 25% discordance: **≈85 items**
  - 10-point difference with 20% discordance: **≈155**
  - 10-point difference with 30% discordance: **≈234**

### Inferences
- **Blind GT protocol to add:**
  1. Write the GT definitions into the sheet before labeling. There should be 4 GT columns: `objectness ∈ {single, part, multiple, background}`, `package_type`, `brand/SKU if readable`, `is_recognizable_by_human ∈ {yes, no}`. The last one keeps "unknown" from counting as wrong when a human couldn't tell either.
  2. Have two people label independently at least 20–30% of items and measure Cohen's κ.
  3. Lock the CSV (hash) before running the models.
  4. Shuffle item order and hide the model name when grading free-form output.
- **Metrics to add to the current set:**
  - **selective accuracy / coverage** (accuracy on items where the model does not answer unknown);
  - **confident-wrong rate** (high confidence and wrong), already in plan.md;
  - a calibration signal, using the logprob of the label token instead of the verbal `high|medium|low` (to get a risk–coverage curve);
  - **probe-variant spread** (box vs crop vs mask), following VPBench;
  - latency p50/p95 and peak VRAM, separating prefill (vision tokens) from decode.
- **T4 specifics for `recog_bench.py`:**
  - Use fp16 + `attn_implementation="sdpa"`; don't copy bf16/FA2 from the model card.
  - Cap `max_pixels` so the small probes don't generate too many vision tokens. Leaving it uncapped makes latency depend on crop size.
  - Run the 4B both fp16 (fits easily in 16 GB per the estimate) and NF4, because NF4 may be slower per token (2B evidence: +56% TPOT).
  - The 8B at fp16 (~17 GB weights by extrapolation) does not fit one T4; it needs NF4 or device_map across 2×T4 on Kaggle. This is my extrapolation, not a measurement.
- Recommend recording `torch.cuda.max_memory_allocated()` and `time-to-first-token` separately. Small probes mean few vision tokens, so latency is mostly JSON decode (~60–100 tokens); `max_new_tokens` should be capped at 128.

### Gaps
- I found no published measurement of Qwen3-VL-2B/4B/8B latency or VRAM on a **T4**. All numbers above are from Jetson or estimates, so this must be measured directly as part of the PoC.
- I don't have numbers on how fp16 vs NF4 affects Qwen3-VL **accuracy** on grounding/recognition.
- No source quantifies the calibration of verbal confidence in Qwen3-VL. The recommendation to use logprobs is an inference.

## Q4. Is 24 instances enough to decide? What minimum is recommended?

### Takeaway
**No — 24 is enough only for a smoke test and to find failure modes, not to choose a backend.** Except for a landslide win (≥6–0 or ≥8–1 discordant items), the A/B/C rules in plan.md cannot be told apart at n=24. Recommendation: **at least ~100 instances in total (≥30 per stratum) for a go/no-go decision. To compare 2 backends with a ~10-point gap, ~150–250 paired items.** The carton stratum should have ≥30 items on its own, since it is the main failure case.

### Cited Findings
- Per-stratum n=8 gives a 95% CI about 57 points wide (50% → 21.5–78.5%), which cannot separate strata. n=24 at 80% gives 59.5–90.8%. n=100 gives 71–87%; n=200 gives 74–85%. — computed with the Wilson interval ([reference](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval))
- The VPBench authors show that **dataset size** is itself a factor that swings model rankings on visually prompted benchmarks. — [arXiv 2512.17875](https://arxiv.org/abs/2512.17875)
- plan.md itself states: "24 instance là exploratory, không đủ để kết luận" ("24 instances is exploratory, not enough to conclude"). — local file `recog/plan.md`

### Inferences
- **Suggested staged design** (so the PoC runs straight through without "test it, then not know what to do next"):
  1. **Stage 0 – smoke (the current 24):** check the parser, JSON validity rate, latency, VRAM, and that the probes are correct. Pass criteria: JSON valid ≥ 95%, no OOM, p95 latency recorded. No model is chosen at this stage.
  2. **Stage 1 – decision set (~120 items = 4 strata × 30: normal, small, ambiguous/group, carton):** blind GT, 2–3 probe variants, Qwen3-VL-2B/4B (fp16 + NF4) vs VLX. Decide A/B/C with McNemar on the paired items, plus a confident-wrong ceiling (e.g. upper CI bound < 10%).
  3. **Stage 2 – retrieval branch:** SigLIP2/DINOv3 embeddings for all segments, 5–10 shots per SKU as a gallery, k-NN top-1/top-5, plus HDBSCAN for unknowns, measured by cluster purity on a set with GT SKUs.
- The decision threshold should be fixed in advance in terms of discordant items, not raw accuracy. Example: "Qwen wins if it is right on ≥X items VLX gets wrong and wrong on ≤Y items VLX gets right, with p<0.05", plus a confident-wrong ceiling.

### Gaps
- No retail-specific benchmark standard was found that prescribes a minimum sample size. The numbers above come from standard statistics applied to this setup, not from a retail paper.
