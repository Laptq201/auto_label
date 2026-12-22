"""Does batching change the answers? Reads the 100 labelled crops one by one, then in batches of 8, through the module's Reader.
Rule fixed before the run: use batch 8 if at least 95 of 100 brands match, else batch 1. Usage: batch_check.py crops out.json task.yaml"""
import glob, json, sys, time
import cv2
sys.path.insert(0, '.')
from autolabel import naming
from autolabel.task import load_task
crops, out, task = sys.argv[1:]; n = load_task(task)['naming']
C = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in sorted(glob.glob(crops + '/*.png'))]; assert len(C) == 100
rd = naming.Reader(n['model']); text = naming.prompt_text(n); rd(C[:1], text, n['side']); res = {}
order = sorted(range(100), key=lambda i: C[i].shape[0] / C[i].shape[1])
for b in (1, 8):
    t = time.time(); a = [None] * 100
    for k in range(0, 100, b):
        for i, x in zip(order[k:k + b], rd([C[i] for i in order[k:k + b]], text, n['side'])): a[i] = x
    res[b] = dict(rows=[dict(text=x) for x in a], sec_per_item=round((time.time() - t) / 100, 2), vram_gb=round(rd.torch.cuda.max_memory_allocated() / 2**30, 2))
br = [[naming.norm(naming.clean(r['text'], n['types'])['brand'] or '') for r in res[b]['rows']] for b in (1, 8)]
same = sum(x == y for x, y in zip(*br)); res['same_brand'] = same; json.dump(res, open(out, 'w'), ensure_ascii=False, indent=0)
print('BATCH_CHECK same brand', same, '| s/item', res[1]['sec_per_item'], res[8]['sec_per_item'], '| GB', res[8]['vram_gb'])
if same < 95:
    s = open(task).read(); open(task, 'w').write(s.replace('naming: ', 'naming:').replace('\n  prompt: short\n', '\n  prompt: short\n  batch: 1\n')); print('USING BATCH 1')
