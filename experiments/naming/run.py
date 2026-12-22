"""Each model reads every crop once: greedy, no thinking, same prompt. Usage: run.py crops_dir out_dir name=repo@revision ..."""
import gc, glob, json, os, sys, time
import torch, transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
PROMPT = ('The picture shows one retail product cut from a shelf photo. Describe only the main product in the middle, '
          'not its neighbours. Reply with JSON only: {"brand": ..., "name": ..., "type": ...}\n'
          'brand: the brand printed on the product, copied as written, or null if you cannot read it.\n'
          'name: the product name or variant printed on it, copied as written, or null if you cannot read it. Do not guess.\n'
          'type: exactly one of beverage, food, oral_care, body_care, medicine_health, feminine_hygiene, air_freshener, household_other.')
crops, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); print('transformers', transformers.__version__)
files = sorted(glob.glob(crops + '/*.png')); assert len(files) == 100
def load(f, side=768):
    im = Image.open(f).convert('RGB'); s = side / max(im.size)
    return im.resize((max(32, round(im.width * s)), max(32, round(im.height * s))), Image.BICUBIC)
for spec in sys.argv[3:]:
    name, repo = spec.split('='); repo, rev = repo.split('@')
    try:
        t = time.time(); proc = AutoProcessor.from_pretrained(repo, revision=rev)
        model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.float16, device_map='cuda').eval()
        load_s = time.time() - t; torch.cuda.reset_peak_memory_stats(); rows, spent = [], 0
        for k, f in enumerate([files[0]] + files, -1):        # k = -1 warms up (kernel compile), not recorded
            msg = [{'role': 'user', 'content': [{'type': 'image', 'image': load(f)}, {'type': 'text', 'text': PROMPT}]}]
            x = proc.apply_chat_template([msg], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt').to('cuda')
            t = time.time()
            with torch.inference_mode(): y = model.generate(**x, max_new_tokens=160, do_sample=False)
            torch.cuda.synchronize(); d = time.time() - t
            if k < 0: continue
            spent += d
            new = y[0, x['input_ids'].shape[1]:]; txt = proc.decode(new, skip_special_tokens=True)
            rows.append(dict(crop=os.path.basename(f), text=txt, sec=round(d, 2), new_tokens=len(new)))
            if k % 25 == 0: print(name, k, round(d, 1), repr(txt[:150]), flush=True)
        json.dump(dict(model=repo, revision=rev, load_s=round(load_s, 1), sec_per_item=round(spent / 100, 2), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), rows=rows), open(f'{out}/{name}.json', 'w'), ensure_ascii=False, indent=0)
        print('MODEL_DONE', name, round(spent / 100, 2), flush=True)
    except Exception as e:
        print('MODEL_FAILED', name, repr(e)[:800], flush=True)
    model = proc = None; gc.collect(); torch.cuda.empty_cache()
