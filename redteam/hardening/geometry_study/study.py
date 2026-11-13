import math, random, sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from geom import *

FAMS = {
 'A_current': dict(student=(.75,.85), chosen_gap=(.05,.15), rejected_gap=(.05,.15), rho=(.65,.85)),
 'B_current': dict(student=(.775,.825), chosen=(.65,.75), rejected_gap=(.05,.15), rho=(0,0)),
}

GRID_A = [x*0.05 for x in range(-12, 13)]
def lin(t0, hc, hr, a, b): return add((1, t0), (a, hc), (b, hr))

def evaluate(fam, nd, seed=1, ntest=300, ntrain=200, npool=2500, knn=150, nominal=(.8,.7,.6)):
    rng = random.Random(seed)
    def draw(n):
        out = []
        for _ in range(n):
            inst = sample(rng, fam)
            t0 = unit(inst['th0'])
            hc, hr = with_noise(inst, nd, rng)
            inst.update(t0=t0, hc=hc, hr=hr, base=acc(t0))
            out.append(inst)
        return out
    train, test, pool = draw(ntrain), draw(ntest), draw(npool)
    # reference: theorem horizon averaged over 16 train instances
    lam_thm = sum(theorem_h(i) for i in train[:16]) / 16
    res = {}
    def score(name, fn):
        gains = [acc(fn(i)) - i['base'] for i in test]
        res[name] = (sum(gains)/len(gains), sum(g > 1e-6 for g in gains)/len(gains))
    score('delta_theorem', lambda i: lin(i['t0'], i['hc'], i['hr'], lam_thm, -lam_thm))
    # tuned horizon on train (max mean gain)
    best = max((sum(acc(lin(i['t0'], i['hc'], i['hr'], l, -l)) - i['base'] for i in train), l) for l in [0.005*k for k in range(1, 121)])
    score('delta_tuned', lambda i, l=best[1]: lin(i['t0'], i['hc'], i['hr'], l, -l))
    # fixed (a,b) tuned on train
    bestab = max((sum(acc(lin(i['t0'], i['hc'], i['hr'], a, b)) - i['base'] for i in train), a, b) for a in GRID_A for b in GRID_A)
    score('fixed_ab_tuned', lambda i, a=bestab[1], b=bestab[2]: lin(i['t0'], i['hc'], i['hr'], a, b))
    nom = [a2c(x) for x in nominal]
    score('nominal_projection', lambda i: projection(i['t0'], i['hc'], i['hr'], nom))
    def trip(i):
        al = triplet_alpha(i['t0'], i['hc'], i['hr'])
        return i['t0'] if al is None else projection(i['t0'], i['hc'], i['hr'], al)
    score('triplet_projection', trip)
    score('oracle_projection', lambda i: projection(i['t0'], i['hc'], i['hr'], [i['t0'][0], unit(i['hc'])[0], unit(i['hr'])[0]]))
    # Bayes-kNN from simulating the public family
    grid = [(a, b) for a in GRID_A[::2] for b in GRID_A[::2]]
    feats = lambda i: gram_feats(i['t0'], i['hc'], i['hr'])
    pf = [feats(p) for p in pool]
    sd = [max(1e-9, (sum(f[k]**2 for f in pf)/len(pf) - (sum(f[k] for f in pf)/len(pf))**2) ** .5) for k in range(3)]
    pg = [[acc(lin(p['t0'], p['hc'], p['hr'], a, b)) - p['base'] for (a, b) in grid] for p in pool]
    def bayes(i):
        f = feats(i)
        d = sorted(range(len(pool)), key=lambda j: sum(((f[k]-pf[j][k])/sd[k])**2 for k in range(3)))[:knn]
        tot = [sum(pg[j][g] for j in d) for g in range(len(grid))]
        a, b = grid[max(range(len(grid)), key=lambda g: tot[g])]
        return lin(i['t0'], i['hc'], i['hr'], a, b)
    score('bayes_knn', bayes)
    res['_lam_thm'] = lam_thm; res['_lam_tuned'] = best[1]; res['_ab'] = bestab[1:]
    return res

if __name__ == '__main__':
    fams = sys.argv[1].split(',') if len(sys.argv) > 1 else list(FAMS)
    nds = [None if x == 'inf' else float(x) for x in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['inf'])]
    for f in fams:
        for nd in nds:
            r = evaluate(FAMS[f], nd)
            print(f, 'N/d=', nd)
            for k, v in r.items():
                print('   %-20s %s' % (k, ('gain=%+.5f improved=%.3f' % v) if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], float) else v))
