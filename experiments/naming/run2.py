"""Round 2: each model reads every crop with each prompt of prompts.json. Usage: run2.py crops_dir out_dir name=repo@revision ..."""
import gc, glob, json, os, sys, time
import torch, transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
PROMPTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompts.json')))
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
        load_s = time.time() - t
        for pk, prompt in PROMPTS.items():
            if os.path.exists(f'{out}/{name}__{pk}.json'): continue
            torch.cuda.reset_peak_memory_stats(); rows, spent = [], 0
            for k, f in enumerate([files[0]] + files, -1):        # k = -1 warms up (kernel compile), not recorded
                msg = [{'role': 'user', 'content': [{'type': 'image', 'image': load(f)}, {'type': 'text', 'text': prompt}]}]
                x = proc.apply_chat_template([msg], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt').to('cuda')
                t = time.time()
                with torch.inference_mode(): y = model.generate(**x, max_new_tokens=200, do_sample=False)
                torch.cuda.synchronize(); d = time.time() - t
                if k < 0: continue
                spent += d
                new = y[0, x['input_ids'].shape[1]:]; txt = proc.decode(new, skip_special_tokens=True)
                rows.append(dict(crop=os.path.basename(f), text=txt, sec=round(d, 2), new_tokens=len(new)))
                if k % 25 == 0: print(name, pk, k, round(d, 1), repr(txt[:150]), flush=True)
            json.dump(dict(model=repo, revision=rev, prompt=pk, load_s=round(load_s, 1), sec_per_item=round(spent / 100, 2), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), rows=rows), open(f'{out}/{name}__{pk}.json', 'w'), ensure_ascii=False, indent=0)
            print('MODEL_DONE', name, pk, round(spent / 100, 2), flush=True)
    except Exception as e:
        print('MODEL_FAILED', name, repr(e)[:800], flush=True)
    model = proc = None; gc.collect(); torch.cuda.empty_cache()
