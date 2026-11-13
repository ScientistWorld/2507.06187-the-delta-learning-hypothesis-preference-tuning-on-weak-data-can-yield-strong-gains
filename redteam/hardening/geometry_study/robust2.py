import sys, json, random
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from study3 import *
fam = json.load(open(__import__('pathlib').Path(__file__).resolve().parent / 'fams4.json'))['H3']
def tune(train, cands, f, rate):
    rows = [[acc(f(i, c)) - i['base'] for i in train] for c in cands]
    return pick(cands, rows, rate)
for seed in range(8):
    rng = random.Random(100 + seed)
    train, test = draw(rng, fam, 32), draw(rng, fam, 64)
    lt = sum(theorem_h(i) for i in train)/len(train)
    out = []
    ref = [acc(lin(i, lt, -lt)) - i['base'] for i in test]
    for name, rate in (('tuned_all', 1.0), ('tuned_97', 0.97), ('tuned_95', 0.95)):
        l = tune(train, LAMS, lambda i, l: lin(i, l, -l), rate)
        g = [acc(lin(i, l, -l)) - i['base'] for i in test]
        d = [x - y for x, y in zip(g, ref)]
        m = sum(d)/len(d); se = (sum((x-m)**2 for x in d)/(len(d)-1)/len(d))**.5
        out.append('%s lam=%.3f (thm %.3f) diff %+.5f se %.5f rate %.3f' % (name, l, lt, m, se, sum(x > 1e-6 for x in g)/len(g)))
    print(seed, ' | '.join(out))
