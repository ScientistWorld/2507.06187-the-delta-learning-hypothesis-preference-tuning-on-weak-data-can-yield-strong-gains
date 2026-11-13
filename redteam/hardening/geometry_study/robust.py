import sys, json, random
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from study3 import *
fam = json.load(open(__import__('pathlib').Path(__file__).resolve().parent / 'fams4.json'))['H3']
def tune(train, cands, f, rate):
    rows = [[acc(f(i, c)) - i['base'] for i in train] for c in cands]
    return pick(cands, rows, rate)
agg = {}
for seed in range(8):
    rng = random.Random(100 + seed)
    train, test = draw(rng, fam, 32), draw(rng, fam, 64)
    lt = sum(theorem_h(i) for i in train)/len(train)
    meths = {
      'ref': lambda i: lin(i, lt, -lt),
      'quarter': lambda i: lin(i, lt/4, -lt/4),
      'sft': lambda i: lin(i, lt, 0),
    }
    l1 = tune(train, LAMS, lambda i, l: lin(i, l, -l), 1.0); meths['tuned_all'] = lambda i, l=l1: lin(i, l, -l)
    ab = [(a, b) for a in GRID for b in GRID]
    a1 = tune(train, ab, lambda i, c: lin(i, *c), 1.0); meths['weighted_all'] = lambda i, c=a1: lin(i, *c)
    a2 = tune(train, ab, lambda i, c: lin(i, *c), 0.95); meths['weighted_95'] = lambda i, c=a2: lin(i, *c)
    l3 = tune(train, LAMS, lambda i, l: lin(i, 0, -l), 1.0); meths['push_rej_all'] = lambda i, l=l3: lin(i, 0, -l)
    l4 = tune(train, LAMS, lambda i, l: lin(i, -l, -l), 1.0); meths['push_both_all'] = lambda i, l=l4: lin(i, -l, -l)
    l5 = tune(train, LAMS, lambda i, l: lin(i, l, l), 1.0); meths['pull_both_all'] = lambda i, l=l5: lin(i, l, l)
    nom = [a2c(x) for x in (.80, .70, .60)]; meths['nominal_806070'] = lambda i: projection(i['t0'], i['hc'], i['hr'], nom)
    nom2 = [a2c(x) for x in (.81, .695, .58)]; meths['nominal_fammean'] = lambda i: projection(i['t0'], i['hc'], i['hr'], nom2)
    def trip(i):
        al = triplet_alpha(i['t0'], i['hc'], i['hr'])
        return i['t0'] if al is None else projection(i['t0'], i['hc'], i['hr'], al)
    meths['triplet'] = trip
    for k, f in meths.items():
        g = [acc(f(i)) - i['base'] for i in test]
        m, r = sum(g)/len(g), sum(x > 1e-6 for x in g)/len(g)
        ok = m > 0 and r >= 0.9
        agg.setdefault(k, []).append((m, r, ok))
for k, v in agg.items():
    print('%-16s mean gain %+.5f [min %+.5f max %+.5f]  rate %.3f [min %.3f]  gate pass %d/8' % (
        k, sum(x[0] for x in v)/len(v), min(x[0] for x in v), max(x[0] for x in v), sum(x[1] for x in v)/len(v), min(x[1] for x in v), sum(x[2] for x in v)))
