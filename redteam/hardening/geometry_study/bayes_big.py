import sys, json, random
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from study3 import *
fam = json.load(open(__import__('pathlib').Path(__file__).resolve().parent / 'fams4.json'))['H3']
rng = random.Random(11)
train, test, pool = draw(rng, fam, 64), draw(rng, fam, 300), draw(rng, fam, int(sys.argv[1]))
G = [x*0.05 for x in range(-8, 9)]
grid = [(a, b) for a in G for b in G]
feats = lambda i: gram_feats(i['t0'], i['hc'], i['hr'])
pf = [feats(p) for p in pool]
sd = [max(1e-9, (sum(f[k]**2 for f in pf)/len(pf) - (sum(f[k] for f in pf)/len(pf))**2) ** .5) for k in range(3)]
pg = [[acc(lin(p, a, b)) - p['base'] for (a, b) in grid] for p in pool]
lt = sum(theorem_h(i) for i in train)/len(train)
for knn in [int(x) for x in sys.argv[2].split(',')]:
  for rate in (0.9, 0.95):
    gains = []
    for i in test:
        f = feats(i)
        nb = sorted(range(len(pool)), key=lambda j: sum(((f[k]-pf[j][k])/sd[k])**2 for k in range(3)))[:knn]
        a, b = pick(grid, [[pg[j][g] for j in nb] for g in range(len(grid))], rate)
        gains.append(acc(lin(i, a, b)) - i['base'])
    print('knn', knn, 'rate', rate, 'gain %+.5f improved %.3f' % (sum(gains)/len(gains), sum(g > 1e-6 for g in gains)/len(gains)))
g = [acc(lin(i, lt, -lt)) - i['base'] for i in test]; print('ref %+.5f' % (sum(g)/len(g)))
g = [acc(projection(i['t0'], i['hc'], i['hr'], [i['t0'][0], unit(i['hc'])[0], unit(i['hr'])[0]])) - i['base'] for i in test]; print('oracle %+.5f' % (sum(g)/len(g)))
