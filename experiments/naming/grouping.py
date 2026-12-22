"""Judge `same_item` on CPU from a run where every mask was read. Usage: grouping.py run_dir [first|last|all]
Proxy (no labels): inside a group, do two members that were both read name the same brand? Plus the labelled crops."""
import json, os, sys, copy
import numpy as np
sys.path[:0] = ['.', 'experiments/naming']
import score2 as z
from autolabel import naming
from autolabel.modules import alive, run_until
from autolabel.task import load_task
from autolabel.predict import read_gz
O, part = sys.argv[1], (sys.argv[2:] or ['all'])[0]
cfg = load_task('experiments/naming/readall.yaml'); n = cfg['naming']
names = sorted(f for f in os.listdir('data/holdout2') if f.endswith('.jpg'))
names = {'first': names[:20], 'last': names[20:], 'all': names}[part]
D = {}
for f in names:
    p = naming.read_path(cfg, O, f)
    if not os.path.exists(p): continue
    segs = alive(run_until(cfg, O, f, 'naming')[1]); rd = read_gz(p); emb = naming.load_emb(naming.emb_path(cfg, O, f))
    D[f] = (segs, [naming.clean(rd[naming.seg_key(s)], n['types']) for s in segs], emb)
N = sum(len(v[0]) for v in D.values()); one = sum(bool(r['brand']) for v in D.values() for r in v[1])
print(len(D), 'images', N, 'masks; brand given when read one by one:', one, round(one / N, 3))
lab = [(x['image'], tuple(x['bbox']), i) for i, x in enumerate(z.items) if x['image'] in D]
def score(field_of):
    c = dict(right=0, wrong=0, blank=0, invented=0, n=0, type=0, nt=0)
    for f, b, i in lab:
        br, al, nm, ty = z.L[i]; k = [j for j, s in enumerate(D[f][0]) if tuple(s['bbox']) == b]
        if not k: c['lost'] = c.get('lost', 0) + 1; continue
        r = field_of(f, k[0]); both = z.norm(r['brand'] or '') + '|' + z.norm(r['name'] or '')
        if ty: c['nt'] += 1; c['type'] += r['type'] in ty
        if br == '-': c['invented'] += bool(r['brand'])
        elif br != '?':
            c['n'] += 1; c['right' if any(a in both for a in al) else 'wrong' if r['brand'] else 'blank'] += 1
    return c
print('one by one    ', score(lambda f, j: D[f][1][j]))
for t in (.7, .75, .8, .85, .88, .9, .92, .94, .96):
    G = {f: naming.groups_of(v[0], v[2], t) for f, v in D.items()}
    for R in (1, 2, 3):
        ans = {}; reads = pairs = agree = review = 0
        for f, gs in G.items():
            rr = D[f][1]
            for g in gs:
                m, rv = naming.merge([rr[i] for i in g[:R]]); reads += len(g[:R]); review += rv * len(g)
                for i in g: ans[f, i] = m
                b = [rr[i]['brand'] for i in g if rr[i]['brand']]
                if R == 1:
                    for a in range(len(b)):
                        for c in range(a): pairs += 1; agree += naming.same_text(b[a], b[c])
        if R == 1: P = agree / max(1, pairs)
        print(f"t={t} reads/group={R} groups={sum(map(len, G.values()))} reads={reads} ({reads / N:.0%}) pair agree={P:.3f} blank={sum(not a['brand'] for a in ans.values()) / N:.0%}", score(lambda f, j: ans[f, j]))
