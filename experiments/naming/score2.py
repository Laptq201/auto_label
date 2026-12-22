"""Round 2 scoring. Fixed before any round-2 run:
- images are split in two halves by a seeded shuffle; prompt chosen per model on dev, reported on test.
- score = brands right - brands wrongly given (near misses included) - brands invented on brandless crops; ties: type right.
Crops the labeller could not read are only counted ("unsure"), never scored. Usage: score2.py answers2/*.json"""
import json, os, re, sys, unicodedata
from difflib import SequenceMatcher
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)) + '/'; items = json.load(open(D + 'items.json'))
norm = lambda s: re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', str(s)).lower().replace('é', 'e'))
null = lambda v: v is None or norm(v) in ('', 'null', 'none', 'unknown', 'na', 'unreadable')
L = {}
for l in open(D + 'labels.txt'):
    if l[0] != '#':
        i, b, n, t = l.rstrip('\n').split('|')
        L[int(i)] = (b, [norm(x) for x in b.split(',')], [norm(x) for x in n.split(',') if x], t.split(',') if t else [])
im = np.array([x['image'] for x in items]); U = sorted(set(im)); perm = np.random.default_rng(11).permutation(len(U))
dev = np.isin(im, [U[i] for i in perm[:len(U) // 2]]); split = {'dev': dev, 'test': ~dev, 'all': dev | True}
def parse(t):
    m = re.search(r'\{.*?\}', t, re.S)
    try: d = json.loads(m.group(0)); return d if isinstance(d, dict) else None
    except Exception: return None
COL = ['n', 'right', 'near', 'wrong', 'silent', 'n_none', 'invented', 'n_unsure', 'unsure_given', 'n_name', 'name', 'n_type', 'type', 'bad', 'leak']
def table(j):
    r = np.zeros((100, len(COL)), int); c = {k: i for i, k in enumerate(COL)}
    for i, x in enumerate(j['rows']):
        d = parse(x['text']); r[i, c['bad']] = d is None; d = d or {}; b, al, nm, ty = L[i]; bv, nv = d.get('brand'), d.get('name')
        both = norm(bv) * (not null(bv)) + '|' + norm(nv) * (not null(nv)); given = not null(bv)
        r[i, c['leak']] = any(w in both for w in ('norvita', 'haldena', 'brandprinted'))
        if b == '-': r[i, c['n_none']] = 1; r[i, c['invented']] = given
        elif b == '?': r[i, c['n_unsure']] = 1; r[i, c['unsure_given']] = given
        else:
            ok = any(a in both for a in al); nr = given and max(SequenceMatcher(None, norm(bv), a).ratio() for a in al) >= .7
            r[i, c['n']] = 1; r[i, c['right' if ok else 'silent' if not given else 'near' if nr else 'wrong']] = 1
        if nm: r[i, c['n_name']] = 1; r[i, c['name']] = any(a in both for a in nm)
        if ty: r[i, c['n_type']] = 1; r[i, c['type']] = d.get('type') in ty
    return r
W = np.array([{'right': 1, 'near': -1, 'wrong': -1, 'invented': -1}.get(k, 0) for k in COL])
if __name__ == '__main__':
    R, J = {}, {}
    for f in sys.argv[1:]:
        k = tuple(os.path.basename(f)[:-5].split('__')); J[k] = json.load(open(f)); R[k] = table(J[k])
    for sp, m in split.items():
        print(f'\n{sp}: {m.sum()} crops, {len(set(im[m]))} images\nmodel | score | ' + ' | '.join(COL) + ' | s/item | GB')
        for k in sorted(R):
            s = R[k][m].sum(0); print(' '.join(k), '|', int(s @ W), '|', ' | '.join(map(str, s)), '|', J[k]['sec_per_item'], '|', J[k]['vram_gb'])
    best = {}
    for k in sorted(R):
        s = R[k][dev].sum(0); v = (int(s @ W), int(s[COL.index('type')]))
        if k[0] not in best or v > best[k[0]][0]: best[k[0]] = (v, k)
    print('\nchosen on dev:', {a: b[1][1] for a, b in best.items()})
    rng = np.random.default_rng(0); T = sorted(set(im[~dev])); ch = [b[1] for b in best.values()]
    for a in range(len(ch)):
        for b in range(a + 1, len(ch)):
            for nme, w in (('score', W), ('type', np.array([k == 'type' for k in COL], int))):
                d = (R[ch[a]] - R[ch[b]]) @ w; g = np.array([d[im == u].sum() for u in T]); bs = g[rng.integers(0, len(T), (5000, len(T)))].sum(1)
                print(f'test {nme}: {" ".join(ch[a])} - {" ".join(ch[b])} = {d[~dev].sum():+d}, 95% by image {np.percentile(bs, [2.5, 97.5])}')
