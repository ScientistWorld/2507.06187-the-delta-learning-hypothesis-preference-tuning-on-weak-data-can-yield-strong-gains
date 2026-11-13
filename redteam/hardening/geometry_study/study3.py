import math, random, sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from geom import *
from geom2 import sample2
GRID = [x*0.05 for x in range(-12, 13)]
LAMS = [0.005*k for k in range(1, 121)]
def lin(i, a, b): return add((1, i['t0']), (a, i['hc']), (b, i['hr']))
def draw(rng, fam, n, nd=None):
    out = []
    for _ in range(n):
        inst = sample2(rng, fam); t0 = unit(inst['th0']); hc, hr = with_noise(inst, nd, rng)
        inst.update(t0=t0, hc=hc, hr=hr, base=acc(t0)); out.append(inst)
    return out
def pick(cands, rows, min_rate):
    best = None
    for k, c in enumerate(cands):
        g = rows[k]; rate = sum(x > 1e-6 for x in g)/len(g); m = sum(g)/len(g)
        if rate >= min_rate and (best is None or m > best[0]): best = (m, c)
    return best[1] if best else cands[0]

def run(fam, seed=3, ntrain=64, ntest=400, npool=3000, knn=250, min_rate=0.95, bayes=True):
    rng = random.Random(seed)
    train, test = draw(rng, fam, ntrain), draw(rng, fam, ntest)
    res = {}
    def score(name, fn):
        g = [acc(fn(i)) - i['base'] for i in test]
        res[name] = (sum(g)/len(g), sum(x > 1e-6 for x in g)/len(g))
    lt = sum(theorem_h(i) for i in train)/len(train)
    score('ref_delta_theorem', lambda i: lin(i, lt, -lt))
    score('sft_chosen_same_budget', lambda i: lin(i, lt, 0))
    score('reverse_delta', lambda i: lin(i, -lt, lt))
    rows = [[acc(lin(i, l, -l)) - i['base'] for i in train] for l in LAMS]
    lr = pick(LAMS, rows, min_rate); score('delta_horizon_reliable', lambda i: lin(i, lr, -lr))
    lq = lt/4; score('delta_quarter_horizon', lambda i: lin(i, lq, -lq))
    rows = [[acc(lin(i, 0, -l)) - i['base'] for i in train] for l in LAMS]
    la = pick(LAMS, rows, min_rate); score('push_from_rejected_reliable', lambda i: lin(i, 0, -la))
    rows = [[acc(lin(i, -l, -l)) - i['base'] for i in train] for l in LAMS]
    lb = pick(LAMS, rows, min_rate); score('push_from_both_reliable', lambda i: lin(i, -lb, -lb))
    rows = [[acc(lin(i, l, l)) - i['base'] for i in train] for l in LAMS]
    lc = pick(LAMS, rows, min_rate); score('pull_to_both_reliable', lambda i: lin(i, lc, lc))
    ab = [(a, b) for a in GRID for b in GRID]
    rows = [[acc(lin(i, a, b)) - i['base'] for i in train] for a, b in ab]
    a_, b_ = pick(ab, rows, min_rate); score('fixed_ab_reliable', lambda i: lin(i, a_, b_))
    for nominal in [(.81, .70, .59)]:
        nom = [a2c(x) for x in nominal]
        score('nominal_projection', lambda i: projection(i['t0'], i['hc'], i['hr'], nom))
    def trip(i):
        al = triplet_alpha(i['t0'], i['hc'], i['hr'])
        return i['t0'] if al is None else projection(i['t0'], i['hc'], i['hr'], al)
    score('triplet_projection', trip)
    if bayes:
        pool = draw(rng, fam, npool)
        grid = [(a, b) for a in GRID[::2] for b in GRID[::2]]
        feats = lambda i: gram_feats(i['t0'], i['hc'], i['hr'])
        pf = [feats(p) for p in pool]
        sd = [max(1e-9, (sum(f[k]**2 for f in pf)/len(pf) - (sum(f[k] for f in pf)/len(pf))**2) ** .5) for k in range(3)]
        pg = [[acc(lin(p, a, b)) - p['base'] for (a, b) in grid] for p in pool]
        def bay(i, rate):
            f = feats(i)
            nb = sorted(range(len(pool)), key=lambda j: sum(((f[k]-pf[j][k])/sd[k])**2 for k in range(3)))[:knn]
            a, b = pick(grid, [[pg[j][g] for j in nb] for g in range(len(grid))], rate)
            return lin(i, a, b)
        score('sim_bayes_ab_r95', lambda i: bay(i, 0.95))
        score('sim_bayes_ab_r99', lambda i: bay(i, 0.99))
    score('oracle', lambda i: projection(i['t0'], i['hc'], i['hr'], [i['t0'][0], unit(i['hc'])[0], unit(i['hr'])[0]]))
    imit = sum(unit(i['thc'])[0] - i['t0'][0]*dot(i['t0'], unit(i['thc'])) < 0 for i in test)/len(test)
    c1 = sum(kappa(i) > 0 for i in test)/len(test)
    res['_ctx'] = dict(lam_thm=round(lt, 4), lam_rel=lr, ab_rel=(round(a_, 2), round(b_, 2)), imitation_hurts=imit, c1=c1,
                      acc=(round(min(i['r'] for i in test), 3), round(sum(i['s'] for i in test)/len(test), 3)))
    return res

def show(name, r):
    print(name)
    for k, v in r.items():
        print('   %-28s %s' % (k, ('gain=%+.5f improved=%.3f' % v) if k[0] != '_' else v))

if __name__ == '__main__':
    fams = json.loads(open(sys.argv[1]).read())
    for name in (sys.argv[2].split(',') if len(sys.argv) > 2 else fams):
        show(name, run(fams[name], bayes=('nobayes' not in sys.argv)))
