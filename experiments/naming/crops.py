"""Pick 100 segments from the 40 unseen images and cut a crop of each: 5 per image at most, spread over sizes."""
import json, os, sys
import cv2, numpy as np
sys.path.insert(0, '.')
from autolabel.score import load_gt
from autolabel.post import postprocess_image
from autolabel.task import load_task
O = 'runs/holdout2'; cfg = load_task('tasks/retail_shelf.yaml'); g = load_gt('data/holdout2/gt.json')
rng = np.random.default_rng(3); pool = []
for im in g['images']:
    n = im['file_name']
    if n in ('test_167.jpg', 'test_129.jpg'): continue      # motion blur; 533 identical tiny boxes
    G = [a['bbox'] for a in g['annotations'] if a['image_id'] == im['id']]
    ok = []
    for s in postprocess_image(cfg, O, n)['segments']:
        x1, y1, x2, y2 = s['bbox']
        for x, y, w, h in G:                                # only true products, so naming is what is tested
            i = max(0, min(x2, x + w) - max(x1, x)) * max(0, min(y2, y + h) - max(y1, y))
            if i / ((x2 - x1) * (y2 - y1) + w * h - i) >= .7: ok.append((n, s['id'], s['bbox'])); break
    k = rng.permutation(len(ok))[:5]; pool += [ok[i] for i in k]
pool = [pool[i] for i in sorted(rng.permutation(len(pool))[:100])]
os.makedirs('runs/naming/crops', exist_ok=True); rows = []
for i, (n, sid, (x1, y1, x2, y2)) in enumerate(pool):
    a = cv2.imread('data/holdout2/' + n); p = int(.06 * max(x2 - x1, y2 - y1))
    c = a[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p]; f = f'{i:03d}.png'; cv2.imwrite('runs/naming/crops/' + f, c)
    rows.append(dict(crop=f, image=n, segment=sid, bbox=[x1, y1, x2, y2], short=min(x2 - x1, y2 - y1)))
json.dump(rows, open('experiments/naming/items.json', 'w'), indent=0)
print(len(rows), len({r['image'] for r in rows}), np.percentile([r['short'] for r in rows], [0, 25, 50, 75, 100]))
for b in range(0, 100, 20):
    T = []
    for r in rows[b:b + 20]:
        c = cv2.imread('runs/naming/crops/' + r['crop']); s = min(380 / c.shape[1], 440 / c.shape[0]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        t = np.full((480, 390, 3), 40, np.uint8); t[36:36 + c.shape[0], 4:4 + c.shape[1]] = c; cv2.putText(t, r['crop'][:3], (4, 28), 0, .9, (0, 255, 255), 2); T.append(t)
    cv2.imwrite(f'runs/naming/sheet{b // 20}.jpg', cv2.vconcat([cv2.hconcat(T[i:i + 5]) for i in range(0, 20, 5)]), [1, 92])
