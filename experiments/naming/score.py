"""Score answers against the blind labels. Prints one row per model, then every brand disagreement."""
import json, re, sys, unicodedata
import numpy as np
D = 'experiments/naming/'; items = json.load(open(D + 'items.json'))
norm = lambda s: re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', str(s)).lower().replace('é', 'e'))
L = {}
for l in open(D + 'labels.txt'):
    if l[0] != '#':
        i, b, n, t = l.rstrip('\n').split('|'); L[int(i)] = (b, [norm(x) for x in b.split(',')], [norm(x) for x in n.split(',') if x], t.split(',') if t else [])
def parse(t):
    m = re.search(r'\{.*?\}', t, re.S)
    try: d = json.loads(m.group(0)); return d if isinstance(d, dict) else None
    except Exception: return None
null = lambda v: v is None or norm(v) in ('', 'null', 'none', 'unknown', 'na', 'unreadable')
R = {}; A = {}
for f in sys.argv[1:]:
    j = json.load(open(f)); k = f.split('/')[-1][:-5]; r = np.full((100, 5), np.nan); A[k] = []
    for i, x in enumerate(j['rows']):
        d = parse(x['text']); bad = d is None; d = d or {}; b, al, nm, ty = L[i]; bv, nv = d.get('brand'), d.get('name'); A[k].append((bv, nv, d.get('type')))
        both = norm(bv) * (not null(bv)) + '|' + norm(nv) * (not null(nv)); r[i, 4] = bad
        if b not in '-?': r[i, 0] = any(a in both for a in al); r[i, 1] = (not r[i, 0]) and not null(bv)      # right; wrong answer given
        if b == '-': r[i, 2] = not null(bv)                                                                     # invented a brand
        if nm: r[i, 3] = any(a in both for a in nm)
        if ty: A[k][i] += (d.get('type') in ty,)
    R[k] = r; ty = [a[3] for a in A[k] if len(a) == 4]
    print(f"{k}: brand right {np.nansum(r[:,0]):.0f}/{(~np.isnan(r[:,0])).sum()} wrong {np.nansum(r[:,1]):.0f} | invented {np.nansum(r[:,2]):.0f}/{(~np.isnan(r[:,2])).sum()} | name {np.nansum(r[:,3]):.0f}/{(~np.isnan(r[:,3])).sum()} | type {sum(ty)}/{len(ty)} | bad json {r[:,4].sum():.0f} | {j['sec_per_item']} s/item {j['vram_gb']} GB")
sh = np.array([x['short'] for x in items])
for lo, hi in ((0, 50), (50, 80), (80, 999)):
    m = (sh >= lo) & (sh < hi) & ~np.isnan(next(iter(R.values()))[:, 0]); print(f'brand, short side {lo}-{hi}px n={m.sum()}', {k: int(np.nansum(r[m, 0])) for k, r in R.items()})
K = list(R); im = np.array([x['image'] for x in items]); U = sorted(set(im)); rng = np.random.default_rng(0)
for o in K[1:]:
    d = np.nan_to_num(R[K[0]][:, 0]) - np.nan_to_num(R[o][:, 0]); g = np.array([d[im == u].sum() for u in U]); bs = g[rng.integers(0, len(U), (5000, len(U)))].sum(1)
    print(f'{K[0]} - {o}: brand {d.sum():+.0f}, 95% by image {np.percentile(bs, [2.5, 97.5])}, only first {int((d > 0).sum())}, only second {int((d < 0).sum())}')
for i in range(100):
    if L[i][0] == '?' or any(not (np.isnan(r[i, 0]) or r[i, 0] == 1) or r[i, 2] == 1 for r in R.values()): print(i, L[i][0], {k: A[k][i][:3] for k in K})
