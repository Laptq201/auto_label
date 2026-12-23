"""Score cached raw results on the white cups: python experiments/cooler/score.py runs/<run>
Totals per setting: 752+756 are for choosing, 753+754 are the check."""
import copy, itertools, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from points import CUP, P, REGION
from autolabel.modules import alive, run_until
from autolabel.predict import raw_path
from autolabel.task import load_task

SETS = [("product",), ("yogurt cup",), ("plastic cup",), ("container",), ("product", "yogurt cup"), ("product", "container"),
        ("product", "yogurt cup", "plastic cup", "container")]
THR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

def score(a):
    run, key, suffix, prompts, t = a
    name = f"tumat_{key}{suffix}.jpg"
    if not all(os.path.exists(raw_path(run, p, name)) for p in prompts):
        return None
    c = copy.deepcopy(load_task("tasks/my_cooler.yaml"))
    if t is not None:        # None: the prompts and thresholds of tasks/my_cooler.yaml as they are
        c["classes"]["product"]["prompts"] = {p: t for p in prompts}
    ctx, segs = run_until(c, run, name)
    k = max(ctx.size) / 3264; x1, y1, x2, y2 = [v * k for v in REGION[key]]
    pts = [(int(x * k), int(y * k)) for x, y in P[key]]
    hit, merged, other = set(), 0, 0
    for s in alive(segs):
        b = s["bbox"]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not (x1 < cx < x2 and y1 < cy < y2): continue
        m = s["mask"]
        inside = [i for i, (x, y) in enumerate(pts) if b[0] <= x < b[2] and b[1] <= y < b[3] and m[y - b[1], x - b[0]]]
        if len(inside) == 1 and 0.3 * CUP * k * k < s["area"] < 2 * CUP * k * k: hit.add(inside[0])
        elif len(inside) > 1: merged += 1
        else: other += 1
    return key, suffix or "_2000", "+".join(prompts), t, len(hit), len(pts), merged, other

if __name__ == "__main__":
    run = sys.argv[1]
    if "--task" in sys.argv:
        names = tuple(load_task("tasks/my_cooler.yaml")["classes"]["product"]["prompts"])
        for k in P:
            print(score((run, k, "", names, None)))
        sys.exit()
    jobs = [(run, k, x, p, t) for k in P for x in ("", "_full") for p in SETS for t in THR]
    with ProcessPoolExecutor(5) as e:
        rows = [r for r in e.map(score, jobs) if r]
    tot = {}
    for r in rows:
        g = tot.setdefault((r[1], r[2], r[3]), {})
        g[r[0]] = r[4:]
    def add(g, keys):
        return [sum(g[k][i] for k in keys if k in g) for i in range(4)]
    print("%-6s %-45s thr | choose 752+756: cups merged other | check 753+754 | each" % ("size", "prompts"))
    for (x, p, t), g in sorted(tot.items(), key=lambda kv: -(lambda a: a[0] - a[2] - a[3])(add(kv[1], ("752", "756")))):
        a, b = add(g, ("752", "756")), add(g, ("753", "754"))
        print("%-6s %-45s %.1f | %d/%d m%d o%d | %d/%d m%d o%d |" % (x, p, t, *a, *b), {k: v[0] for k, v in sorted(g.items())})
