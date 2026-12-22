# Codebase audit (auto_label) + one-session Colab run (CLI workflow from camera-2d-layout)

Scope: read-only audit of `~/code/auto_label` (8 .py files, 1240 lines, no git), the Colab CLI workflow in
`~/code/camera-2d-layout`, the installed CLI (`colab version` = 0.8.1; `colab --help`, `colab <sub> --help`,
`colab readme`, `colab skill` read locally) and web sources on Colab limits/costs (late 2026). Nothing was modified, no
Colab VM was started. Local-file citations use absolute paths.

## For each auto_label file: what does it do, what args, what does it read/write, what breaks if run on Colab today?

### Takeaway
The repo is a set of independent single-image scripts with no driver, no shared library, no tests, no config/version
record, and two hard breaks for chaining: (a) the product segments that `combine_segments.py`/`shelf_bands.py` were
tuned on came from `run10.py` (tiled, Kaggle-only, missing locally), and (b) `make_manifest.py` reads hardcoded
`/tmp/opencode/...` paths that were deleted. GPU is needed only by `segment_text.py`, `shelf_segment.py` (SAM3) and
`recog_bench.py --backend qwen`; everything else is CPU. The `vlx` backend cannot run anywhere today (needs `probe.py` +
VLX server, Kaggle-only).

### Cited Findings

Repo-level
- Not a git repo; compute documented as Kaggle 2xT4 via SSH, code/data at `/root/work`; `/tmp/opencode` wiped on reboot;
  older files (`run_all.py`, `probe.py`, `vlx_server.py`, `run10.py`, `pf_propose.py`, `sam3_seg.py`, `shape_filter.py`)
  exist only on Kaggle `/root/work/vlx-test/` — [README.md](/home/lapquang/code/auto_label/README.md)
- No `tests/`, no `requirements.txt`/`pyproject`, no shared module: `rle_encode`/`rle_decode`/`font_for`/`label_at` are
  copy-pasted in 5 files — file listing of `/home/lapquang/code/auto_label` (pipeline/, shelf/, recog/ only).
- Images used so far (`test_0..3.jpg` from SKU110K, `vin_0/1.jpg` web cartons) are not on this machine (find over `~`
  found none); plan expects them at `/root/work/data/sku110k/data/` and `/root/work/data/web/` —
  [recog/plan.md](/home/lapquang/code/auto_label/recog/plan.md)
- Common output format: COCO-style RLE, column-major, **on the bbox crop** (`size=[h,w]`, `bbox=[x1,y1,x2,y2]`), not
  full-image RLE (so it is not directly pycocotools-compatible) —
  [pipeline/segment_text.py](/home/lapquang/code/auto_label/pipeline/segment_text.py) (`rle_note`).

Per file

| File | Does | Args | Reads | Writes | GPU | Colab breakage today |
|---|---|---|---|---|---|---|
| `pipeline/segment_text.py` (195 l) | SAM3 text prompt on ONE image, min-area filter, optional union-find merge of fragments (IoU>0.3 or IoM>0.6) | `image`, `--text`(box), `--model`(env `C2D_SAM3` or `facebook/sam3`), `--threshold`0.3, `--mask-threshold`0.5, `--min-area`200, `--merge`, `--merge-iou`, `--merge-iom`, `--outdir` | image; SAM3 weights | `segments.json` (id, label=prompt, score, members, bbox, size, area, rle), `segments_ids.jpg` | yes (fp16 on CUDA, fp32 CPU) | default model is gated `facebook/sam3` → needs HF token unless `C2D_SAM3=/content/drive/MyDrive/c2d_results/hf_weights/sam3` + `HF_HUB_OFFLINE=1`; needs recent `transformers` (`Sam3Model`, `dtype=` kwarg) → `pip install -U transformers accelerate`; reloads the 3.4 GB model on every call (one image × one prompt per process); no tiling; one prompt per run, no cross-prompt merge; json omits threshold/model/version; font fallback path `/root/work/pfrpn-env/...` (harmless, DejaVu exists on Colab normally) |
| `pipeline/redraw_segments.py` (69 l) | redraw a segments.json with ids | `segments_json`, `--image`, `--out` | json + image | one jpg | no | fine on CPU |
| `shelf/shelf_segment.py` (189 l) | SAM3 "shelf" masks → keep long thin strips (w≥0.2W, h≤0.12H) → centreline polylines → iterative merge (y_tol 45 px, hardcoded) | `image`, `--outdir`, `--text`(shelf), `--sam3-model`, `--threshold`, `--mask-threshold`, `--min-width-frac`, `--max-height-frac` | image, SAM3 | `shelf_segments.json` (raw_masks, lines, segments with points+rle), `shelf_lines.jpg` | yes | same SAM3 load issues; second full model load per image; merge thresholds in px not exposed (resolution-dependent) |
| `shelf/shelf_lines.py` (107 l) | classical CV: projection profile peaks + Hough near-horizontal lines | `image`, `--out`, `--width`1000, `--min-gap`35, `--prom`0.10, `--min-len`0.25, `--json-out` | image | overlay jpg, optional json (`projection_y`, `hough_y`, `bands`) | no | runs (cv2/scipy preinstalled on Colab) but its json schema is **not consumed** by any downstream script → diagnostic branch only |
| `shelf/combine_segments.py` (120 l) | product + shelf segments into one id space | `--product-json`, `--shelf-json`, `--image`, `--outdir` | both jsons + image | `final_segments.json`, `final_segments.jpg` | no | asserts image size == both json sizes; docstring expects product json from `tile_b/segments.json` (run10, has `tiles` key) — superseded by shelf_bands |
| `shelf/shelf_bands.py` (254 l) | 1 shelf = 1 band between sorted polylines; assigns `shelf_id` to each product by mask overlap; optional `--split-busy` adds projection lines inside crowded bands | `--product-json`, `--shelf-json`, `--image`, `--outdir`, `--min-band-height`60, `--split-busy`, `--split-factor`1.8, `--add-projection` | both jsons + image | `final_bands.json` (products with shelf_id + shelf_band RLE), `final_bands.jpg` | no | full-image H×W bool mask per band and per-column Python loop (slow on large images but CPU-OK); `<2` shelf lines → no bands, every product gets `shelf_id=None` silently |
| `recog/make_manifest.py` (116 l) | deterministic 24-instance manifest (8 normal / 8 small / 8 ambiguous) + blank eval sheet | `--outdir`, `--seed` (unused) | **hardcoded** `SOURCES = /tmp/opencode/run12/img{0..3}/segments.json, /tmp/opencode/vin/vin{0,1}/segments.json` (silently skipped if missing) | `manifest.json`, `eval_sheet.csv` | no | all sources missing → `areas[...]` IndexError on empty list; expects labels `product/box/bottle/can/unknown` and `members>1` that only run12/run10 output had (segment_text writes label = prompt text, never `unknown`) |
| `recog/recog_bench.py` (190 l) | per-instance probe (25% context crop + red box) → backend `vlx` or `qwen` → `results.json` | `--manifest`, `--image-dir`, `--backend {vlx,qwen}`, `--outdir`, `--model` Qwen/Qwen3-VL-4B-Instruct, `--four-bit`, `--margin`, `--pad`, `--temperature`, `--max-new-tokens`160, `--limit` | manifest + images; Qwen weights from HF | `probes/probe_NNN.png`, `results.json` (+raw text, latency, peak VRAM) | qwen: yes | `vlx`: `import probe` (missing) + VLX server port 8766 → impossible; `qwen`: downloads ~9 GB weights from HF each new VM unless cached on Drive; `--four-bit` needs `bitsandbytes`; no checkpoint/resume (results written only at the end); `sum(lat)/len(lat)` ZeroDivision if 0 instances; no `torch.cuda.reset_peak_memory_stats` (peak is cumulative incl. load) |
| `recog/plan.md` | PoC protocol, metrics, decision rule A/B/C (blind GT before outputs) | — | — | — | — | run commands are Kaggle paths |

- camera-2d-layout's SAM3 loader uses the same env var name `C2D_SAM3` and `Sam3Model.from_pretrained(model_id, dtype=dtype)`,
  so the auto_label scripts are already compatible with the Drive copy — [segmentation.py](/home/lapquang/code/camera-2d-layout/src/camera2d/segmentation.py) (lines 25-59); [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md) (Colab, "Token HF").

### Inferences
- Stage graph today (per image): `segment_text` (GPU, product prompt[s]) ∥ `shelf_segment` (GPU) → `shelf_bands` (CPU) →
  [all images] → `make_manifest` (CPU) → manual blind GT fill → `recog_bench --backend qwen` (GPU) → metrics (no script).
  `combine_segments` and `shelf_lines` are side branches; `redraw_segments` is a viewer.
- The biggest hidden gap is quality, not plumbing: the dense SKU110K shelves were segmented by `run10.py` (tiling) whose
  logic is not in the repo; single-pass `segment_text` on a dense shelf is untested here and may give different counts.
- Missing for end-to-end: a driver that loads SAM3 once and loops images×prompts; a manifest/config file listing images
  and prompts; label vocabulary across multiple prompts (merge/NMS across prompts, `unknown`); `make_manifest` taking
  `--sources` from the run directory; a metrics script that joins `eval_sheet.csv` with `results.json`; tests (RLE round-trip,
  merge_masks, merge_lines, build_bands with crossing lines, manifest determinism).
- Reproducibility gaps: no git hash, no params in most outputs (segment_text json lacks threshold/model; shelf_bands lacks
  args), no package versions, GPU non-determinism unmeasured, `--seed` unused.

### Gaps
- `run10.py`, `run_all.py`, `sam3_seg.py`, `shape_filter.py`, `probe.py`, `vlx_server.py` could not be audited (Kaggle-only);
  whether they are needed (esp. tiling from run10) must be decided by the user.
- SAM3's max detections per image (fixed query count) vs ~150 products/image on SKU110K was not verified from a source.
- Whether the 6 bench images are anywhere other than Kaggle is unknown.

## What is the minimal set of changes so the whole pipeline runs from one command on Colab with outputs on Drive?

### Takeaway
Keep the scripts, add one thin layer: `git init` + a `jobs.yaml/json` run manifest + `colab/run_session.py` driver (loads
SAM3 once, loops images×prompts, skips finished outputs, writes to `MyDrive/auto_label_runs/<run_id>/`, ends with
`summary.json` incl. git hash) + a `colab/session.sh` launcher copied from camera-2d-layout's pattern. Fix the 3 hard
blockers (hardcoded `/tmp/opencode` sources, model reload per call, data/weights not on Drive).

### Cited Findings
- camera-2d-layout's proven job pattern: tar `src` → `colab upload` → background `nohup bash x.sh > /content/x.log 2>&1 &`
  launched via `colab exec` with `subprocess.Popen`, poll log tail with `colab exec`, print a sentinel (`SEGDONE`,
  `SCENE_DONE`, `LOCODONE`), `|| echo XFAIL` per step, `[ -f out ] ||` to skip finished steps, `timeout N` per step —
  [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md); [colab_scene_cpu.sh](/home/lapquang/code/camera-2d-layout/scripts/colab_scene_cpu.sh); [colab_loco.sh](/home/lapquang/code/camera-2d-layout/scripts/colab_loco.sh)
- Offline SAM3: `export C2D_SAM3=/content/drive/MyDrive/c2d_results/hf_weights/sam3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; unset HF_TOKEN`
  — [colab_sam3_t4.sh](/home/lapquang/code/camera-2d-layout/scripts/colab_sam3_t4.sh)
- Caches as one tarball on Drive (`mmp_cache.tar.gz`, 64 MB) untarred into `/content` to skip rebuild after a runtime was
  deleted — [progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md) (2026-12-17 tri shelves v8)
- CLI facts relevant to a driver: `colab exec -f file.py` sends a local file without upload; `--env KEY=VALUE`;
  `--timeout` = seconds without output before failing (default 30, 0 = no limit); exit codes propagate; kernel state persists
  across `exec` calls; `colab install -s NAME -r requirements.txt` uses `uv pip install --system`; `colab log -s NAME -o x.md`
  exports history; `colab run [--gpu T4] script.py args` = new+exec+stop in one command; `colab ssh -s NAME -- CMD` for
  one-shot shell with exit status — `colab exec --help`, `colab run --help`, `colab install --help`, `colab skill` (CLI 0.8.1, local).
- `colab drivemount` needs a human (consent per VM) — `colab skill` ("auth/drivemount genuinely require a human");
  camera-2d-layout workaround with link pasted in chat — [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md)
- HF cache location is set by `HF_HOME` or `HF_HUB_CACHE` — [HF Hub manage cache](https://huggingface.co/docs/huggingface_hub/main/en/guides/manage-cache)
- `PIP_CACHE_DIR` on Drive reported to speed repeated sessions (course guide, low authority) — [HackMD guide](https://hackmd.io/@bok-ai-lab/Sk89Jltugl)
- Drive files "may be stored in a distant region from your Colab runtime" (slow reads) — [Colab FAQ](https://research.google.com/colaboratory/faq.html)

### Inferences
Minimal change list (ordered; each item small):
1. `git init` locally, commit current state; the launcher writes `VERSION.json` = `git rev-parse HEAD`, `git status --porcelain`
   dirty flag, date, into the tarball; driver copies it into every run dir and `summary.json`. (camera-2d-layout records
   commits only in progress.md, never in outputs — reuse the habit, improve it.)
2. Extract `common.py` (rle, sam3 load, font) or at least make `segment_text`/`shelf_segment` importable functions
   `segment(model, proc, img, text, ...)` so a driver loads SAM3 **once** per session (currently ~65 s Drive load per call
   ⇒ 6 images × (products+shelf) = 12 loads ≈ 13 min wasted).
3. Copy SAM3 weights Drive → `/content/models/sam3` once (`cp -r` or `rsync`) then load locally; same for Qwen
   (`MyDrive/auto_label/hf_weights/Qwen3-VL-4B-Instruct`, download once with `snapshot_download`, not gated).
4. Put inputs on Drive: `MyDrive/auto_label/data/bench/{test_0..3,vin_0,1}.jpg` (+ any GT) — one-time, by the user or via
   the Drive connector; driver never downloads datasets locally (camera-2d-layout rule).
5. `jobs.json` (in repo): run_id, images, prompts per image, thresholds, stages enabled, qwen settings. Driver = for each
   stage, for each item: skip if `<out>/DONE` exists; else run, write outputs + `DONE`; catch exception → write
   `ERROR.txt`, continue; append one line per item to `progress.jsonl` on Drive (checkpoint survives VM loss).
6. `make_manifest.py --sources <run_dir>/*/segments.json` (replace hardcoded `SOURCES`); guard empty pools.
7. `recog_bench.py`: write `results.jsonl` per instance (resume by id), `reset_peak_memory_stats` after load, guard n=0.
8. End of driver: `summary.json` = version, args, per-stage counts/timings, n_segments per image, products-per-band,
   peak VRAM, errors list, pip freeze hash; plus a contact sheet jpg. Sentinel line `RUN_DONE <run_id>`.
9. `requirements-colab.txt` pinned (transformers, accelerate, bitsandbytes) installed with `colab install -r`.
10. Tests runnable locally on CPU without SAM3 (RLE round-trip, merge_masks, merge_lines, build_bands, manifest on a
    fixture json) — `pytest` before each session so the session never debugs code.

### Gaps
- No measured Drive→/content copy speed for 3.4 GB; only the ~65 s "model load from Drive" figure exists.
- Whether `colab run` (ephemeral) can mount Drive non-interactively: not documented; since consent is per VM and needs a
  human, `colab run` is likely unusable for Drive-based jobs (inference, not verified).

## What did camera-2d-layout learn (timings, costs, failure modes) that should be reused?

### Takeaway
The CLI workflow works end to end (new → upload tarball → drivemount with one human tap → background job → poll log →
download small files → stop → usage). Costs are tiny for CPU (0.02–0.04 CU per job) and small for T4 (0.23 CU for a 145 s
SAM3 job; ~1.8 CU for a whole T4 session including setup/idle), balance ~177 CU. Failure modes: late consent tap,
`exec` read timeout / "Connection was lost" while GPU busy, runtime deleted mid-run (lost local state), idle VMs burning CU.

### Cited Findings
- Verified with CLI 0.8.1 on 2026-12-19: CPU `new/exec/upload/drivemount/download/stop`; src tarball upload ~1 s; map step
  from caches < 90 s — [progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md) (2026-12-19 Colab CLI)
- SAM3 on T4 offline from Drive copy (3.4 GB): 6 cameras ≈ 145 s total, **model load from Drive ≈ 65 s**, ≈ 0.23 compute
  units; FlexGlue on T4 36 s — same entry.
- A T4 session (SAM3 check on retail_1) ≈ 1.8 compute units for the session — [progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md) (2026-12-19 second environment)
- CPU jobs: ~3 min (balance 177.15 CU after), LOCO 7 variants ~9 min (177.12 CU), 12 maps ~0.02 CU, diagnosis ~0.04 CU — progress.md entries 2026-12-19..21.
- Drive consent: every new VM needs one tap; CLI opens the page in a browser the user can't see → agent reads the
  `https://accounts.google.com/...` link from the log and pastes it; works from phone; mount fails if tap > ~2 min after
  request; re-running `drivemount` then works without a new tap. Background form:
  `(sleep 100; echo) | BROWSER=true timeout 290 colab drivemount -s <name> > dm.log 2>&1 &`, check for "Mounted at /content/drive"
  — [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md); [progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md)
- `colab exec` has a ~10 s read timeout when the kernel is busy and can report "Connection was lost" during heavy GPU
  work; the VM is still alive, re-run the log read — [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md)
- Keep one machine for the whole batch to avoid re-consent; CPU by default, T4 only when needed; stop immediately; check
  `colab sessions` and `colab usage` after — [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md); [check_env.sh](/home/lapquang/code/camera-2d-layout/scripts/check_env.sh) (prints sessions + balance at session start)
- Runtime deletion lost caches once (rebuild ~35 min on T4) → caches as tarballs on Drive; a later run "dropped after
  retail_6" so retail_7 missed a step (no resume) — [progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md) (2026-12-17, 2026-12-18)
- HF token never in files/logs; gated SAM3 fetched once in a notebook using Colab Secrets, then used offline —
  [AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md)
- Fallback when the CLI fails: Drive job worker (`inbox/`, `status.json` heartbeat, stale > 3 min = dead, `STOP` file,
  per-job `# timeout:` / `# gpu:` headers, interrupted jobs not auto-rerun) — [spec_colab_worker.md](/home/lapquang/code/camera-2d-layout/docs/specs/spec_colab_worker.md)
- `pip install -q -U transformers accelerate` needed once per VM for SAM3 — [colab_sam3_t4.sh](/home/lapquang/code/camera-2d-layout/scripts/colab_sam3_t4.sh)
- Unrecognised `--gpu` silently falls back to A100; a 400 on `colab new` with accelerator = no entitlement — `colab skill` (local, CLI 0.8.1)

### Inferences
- The 1.8 CU vs 0.23 CU gap means most T4 cost is setup/idle/poll time, not compute: the plan must minimise wall time with
  the VM up (prepare everything locally, one launcher, no interactive debugging on a GPU VM).
- Do CPU-only stages (shelf_bands, manifest, metrics) on the same VM after GPU stages rather than starting a CPU VM
  (re-consent costs more human time than the few minutes of T4 at ~1.2 CU/h); or run them locally since they are light
  (inference).
- Reuse the sentinel + `XFAIL` grep pattern so one `colab exec` poll tells the state.

### Gaps
- No camera-2d-layout measurement of Qwen3-VL latency/VRAM on T4; the auto_label PoC never ran Qwen (only planned).
- No record of a single job > ~35 min via the CLI, so the behaviour of long background jobs with an idle kernel under the
  CLI is unmeasured.

## What Colab limits (2026) constrain one session?

### Takeaway
T4 ≈ 15 GB usable VRAM at ≈ 1.15–1.19 CU/h (~$0.12/h); CPU (2 cores, 12 GiB) ≈ 0.08 CU/h. Max VM life is 12 h free /
24 h paid; idle timeout unpublished (~90 min commonly cited); Drive mount needs a human tap per VM; local disk is wiped
when the VM ends. A 6-image SAM3 + 24-instance Qwen PoC fits comfortably in one < 1 h T4 session (~1–2 CU).

### Cited Findings
- T4: 15 GB usable (16 GB marketed, 1 GB ECC), 1.19 CU/h, $0.12/h; L4 22.5 GB 1.71 CU/h; A100-40 5.40; prices checked
  2026-03-10, "fluctuate" — [McCormick, Colab GPUs Features & Pricing (updated Mar 2026)](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
- Measured with google-colab-cli v0.8.0 (Nov 24 2026): CPU 2 cores/12 GiB **0.08 CU/h**; T4 15,360 MiB **1.15 CU/h**; L4 1.94;
  G4 10.05; idle VM still burns CU; units expire after 90 days; single VM capped at 24 h —
  [Flavio Copes, What you can actually do with Google Colab](https://flaviocopes.com/google-colab)
- Plans (US list, same source): PAYG $9.99/100 CU; Pro $9.99/mo 100 CU; Pro+ $49.99/mo 600 CU with background execution —
  [Flavio Copes](https://flaviocopes.com/google-colab). Official signup page content not retrievable — [Colab signup](https://colab.research.google.com/signup) (fetch returned only title).
- Official: VMs deleted when idle and have a maximum lifetime; "Colab does not publish these limits"; idle timeouts apply
  only when code execution terminates; free notebooks run at most 12 h; Pro+ continuous execution up to 24 h with
  sufficient CU; exhausted balance reverts to free-tier policy; Drive access must be granted every new runtime —
  [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Idle ~90 min (free, approximate), max 12 h free / 24 h Pro/Pro+, 1 concurrent session typical for free/Pro — third-party,
  self-declared unverified — [apis.io Colab rate limits (2026-05-05)](https://apis.io/rate-limits/google-colab/google-colab-rate-limits/)
- CLI README 0.8.1: "Sessions stay alive as long as the kernel is active, with the Colab backend automatically maintaining
  liveness"; `colab stop` releases; idle VMs burn CU — `colab readme`, `colab skill` (local). An index of the repo mentions a
  background keep-alive against ~90 min idle pruning — [google-colab-cli (Algolia mirror)](https://docsearch.algolia.com/mcp/docs/repo/googlecolab/google-colab-cli) (not confirmed in the official README).
- Colab Enterprise (different product) idle shutdown default 180 min, configurable 10 min–24 h —
  [Colab Enterprise idle shutdown](https://docs.cloud.google.com/colab/docs/idle-shutdown); T4 there $0.42/h — [Colab Enterprise pricing](https://cloud.google.com/colab/pricing)
- Account state: ~177 CU balance as of 2026-12-19..21 — [progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md)

### Inferences
- Budget: a 1 h T4 session ≈ 1.2 CU ≈ 0.7% of balance; cost is not the constraint, **human attention (consent tap) and
  "what next" planning are**.
- VRAM: SAM3 fp16 + Qwen3-VL-4B fp16 (~8–9 GB weights) both fit 15 GB only if run sequentially with `del model;
  torch.cuda.empty_cache()` between stages (the scripts already do this for SAM3); `--four-bit` is optional on T4.
  T4 has no fast bf16, so fp16 (as coded) is right (inference from hardware specs; not source-checked here).
- Session structure that fits these limits: (0) local: pytest + `git commit` + build tarball + dry-run driver on CPU with
  `--limit 1 --device cpu` stubs; (1) `colab new -s al --gpu T4`; upload tarball + jobs.json; (2) drivemount with chat link;
  (3) `colab install -r requirements-colab.txt`; (4) launch driver in background, write log to `/content/run.log` and copy
  progress to Drive; (5) poll every few minutes via `colab exec` (also counts as kernel activity); (6) on `RUN_DONE`:
  `colab download summary.json` + contact sheet, `colab log -o session.md`, `colab stop`, `colab usage`; (7) locally:
  read summary, fill blind GT before looking at Qwen output, apply decision rule A/B/C from plan.md.
- Write a "next actions" field into `summary.json` (e.g. which stage failed, which images had 0 shelf lines) so the
  post-session step is mechanical.

### Gaps
- No official Google 2026 table of CU/h per runtime was retrievable; rates above are third-party measurements (two
  sources agree within ~3% for T4).
- Consumer-Colab idle timeout under the CLI with a background process and no `exec` traffic: not documented officially.
- Drive read throughput from Colab for multi-GB files: no source found.
