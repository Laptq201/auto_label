#!/usr/bin/env python3
"""recog_bench.py - one-variable PoC: same SAM3 instances, different Recognition backend.

For every manifest instance it builds the SAME probe image (context crop with a red
box around the target) and asks a backend to recognise the marked instance.

Backends:
  vlx   VLX-Seek server (probe.detect, box list)          -- needs the VLX server
  qwen  Qwen3-VL via transformers (local)                  -- needs the HF weights

Example:
  python recog_bench.py --manifest manifest.json --image-dir /root/work/data/bench \
      --backend vlx --outdir out/vlx
  python recog_bench.py --manifest manifest.json --image-dir /root/work/data/bench \
      --backend qwen --model Qwen/Qwen3-VL-4B-Instruct --four-bit --outdir out/qwen
"""
import argparse
import json
import os
import time

from PIL import Image, ImageDraw

CATEGORIES = ["bottle", "can", "box", "product", "unknown"]

PROMPT = """You are a visual instance recognition system.

The input image contains a red bounding box marking ONE candidate instance.

Determine:
1. Is the marked region a complete individual object (product, package, carton, ...)?
2. What is its semantic category?
3. Is the region a complete object or only a fragment of a larger object?

Available categories: {categories}

Rules:
- Only describe the object inside the red box, not its neighbours.
- Do not invent brand names or text that is not clearly visible.
- Do not infer details that are not visually supported.
- Use "unknown" when the evidence is insufficient.
- Do not assume every candidate is a valid object.

Return JSON only, with exactly these keys:
{{"decision": "target|not_target|uncertain",
  "label": "one category or unknown",
  "instance_integrity": "single_object|object_part|multiple_objects|unclear",
  "confidence": "high|medium|low",
  "evidence": "short visual justification"}}"""


def make_probe(img, bbox, margin, pad):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    mx, my = int(w * margin), int(h * margin)
    cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
    cx2, cy2 = min(img.width, x2 + mx), min(img.height, y2 + my)
    crop = img.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    local = [x1 - cx1 - pad, y1 - cy1 - pad, x2 - cx1 + pad, y2 - cy1 + pad]
    dr = ImageDraw.Draw(crop)
    dr.rectangle(local, outline=(255, 0, 0), width=max(2, int(min(crop.size) / 200)))
    return crop, local


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ----------------------------------------------------------------- backends
def vlx_backend(probe_path, local_box, args):
    import probe
    t0 = time.perf_counter()
    res = probe.detect(probe_path, [local_box], CATEGORIES[:-1], args.temperature,
                       max_new_tokens=args.max_new_tokens)
    dt = time.perf_counter() - t0
    acc = res.get("result_bbox_list", [])
    best, lab = 0.0, None
    for a in acc:
        v = iou(local_box, [a["xmin"], a["ymin"], a["xmax"], a["ymax"]])
        if v > best:
            best, lab = v, a["label"]
    return {"decision": "target" if best > 0.5 else "not_target",
            "label": lab or "unknown", "instance_integrity": "unclear",
            "confidence": "n/a", "evidence": f"vlx accepted {len(acc)} box(es), best IoU {best:.2f}",
            "latency_s": round(dt, 3)}


def load_qwen(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    kwargs = {}
    if args.four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
    proc = AutoProcessor.from_pretrained(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, device_map=dev, **kwargs).eval()
    return proc, model, dev


def qwen_backend(proc, model, dev, image, args):
    import torch
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": PROMPT.format(categories=", ".join(CATEGORIES))}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[image], return_tensors="pt")
    inputs = {k: (v.to(dev, dtype=torch.float16) if v.is_floating_point() else v.to(dev))
              for k, v in inputs.items()}
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    dt = time.perf_counter() - t0
    gen = out[:, inputs["input_ids"].shape[1]:]
    txt = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
    raw = txt
    if txt.startswith("```"):
        txt = txt.strip("`")
        txt = txt[txt.find("{"):]
    try:
        d = json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
    except Exception:
        d = {"decision": "uncertain", "label": "unknown", "instance_integrity": "unclear",
             "confidence": "low", "evidence": "unparseable output"}
    d["latency_s"] = round(dt, 3)
    d["raw"] = raw
    d["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else 0
    return d


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--backend", choices=["vlx", "qwen"], required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--pad", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.outdir, "probes"), exist_ok=True)

    man = json.load(open(args.manifest))["instances"]
    if args.limit:
        man = man[:args.limit]

    if args.backend == "qwen":
        proc, model, dev = load_qwen(args)
        runner = lambda img, probe_path, box: qwen_backend(proc, model, dev, img, args)
    else:
        runner = lambda img, probe_path, box: vlx_backend(probe_path, box, args)

    results = []
    for m in man:
        img = Image.open(os.path.join(args.image_dir, m["image"])).convert("RGB")
        probe_img, local_box = make_probe(img, m["bbox"], args.margin, args.pad)
        probe_path = os.path.join(args.outdir, "probes", f"probe_{m['id']:03d}.png")
        probe_img.save(probe_path)
        r = runner(img, probe_path, local_box)
        r.update({"id": m["id"], "stratum": m["stratum"], "image": m["image"],
                  "bbox": m["bbox"], "label_in": m["label_in"], "members": m["members"]})
        results.append(r)
        print(f"[{m['id']:02d}] {m['stratum']:9s} {m['image']:12s} "
              f"decision={r['decision']:10s} label={r['label']:8s} "
              f"integrity={r['instance_integrity']:15s} {r['latency_s']}s", flush=True)

    json.dump({"backend": args.backend, "model": args.model if args.backend == "qwen" else "vlx-seek-1.5-10b-4bit",
               "manifest": args.manifest, "prompt": PROMPT, "results": results},
              open(os.path.join(args.outdir, "results.json"), "w"), indent=1)
    lat = [r["latency_s"] for r in results]
    print(f"\n{args.backend}: n={len(results)} target={sum(r['decision'] == 'target' for r in results)} "
          f"uncertain={sum(r['decision'] == 'uncertain' for r in results)} "
          f"latency mean={sum(lat) / len(lat):.3f}s total={sum(lat):.1f}s")
    print("wrote", os.path.join(args.outdir, "results.json"))


if __name__ == "__main__":
    main()
