"""Preview population-limit scores of reference, variants and shortcuts on the realized instances.
Every candidate lies in span(theta_0, theta_c, theta_r), so the 4x4 Gram with theta_star suffices."""
import json, math, sys, base64, struct
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
def dec(s):
    raw = base64.b64decode(s); return list(struct.unpack(f'<{len(raw)//4}f', raw))
def dot(a, b): return math.fsum(x*y for x, y in zip(a, b))
def load(path):
    out = []
    for it in json.load(open(path))['instances']:
        v = {k: dec(it[k]) for k in ('theta_star', 'theta_0', 'theta_c', 'theta_r')}
        n = {k: math.sqrt(dot(x, x)) for k, x in v.items()}
        keys = ['theta_star', 'theta_0', 'theta_c', 'theta_r']
        G = [[dot(v[a], v[b])/(n[a]*n[b]) for b in keys] for a in keys]
        out.append(dict(id=it['id'], exp=it['experiment'], G=G, n0=n['theta_0']))
    return out
def cosg(i, w):
    # candidate = w0 t0 + w1 tc + w2 tr (unit vectors); cos with star
    G = i['G']; num = sum(w[k]*G[0][k+1] for k in range(3))
    den = math.sqrt(max(1e-300, sum(w[a]*w[b]*G[a+1][b+1] for a in range(3) for b in range(3))))
    return max(-1, min(1, num/den))
def acc_c(c): return 1 - math.acos(c)/math.pi
def gain(i, w): return acc_c(cosg(i, w)) - acc_c(i['G'][0][1])
def theorem_h(i):
    G = i['G']; a0, ac, ar = G[0][1], G[0][2], G[0][3]
    kappa = (ac - ar) - a0*(G[1][2] - G[1][3]); vv = 2 - 2*G[2][3]
    return kappa*i['n0']/(4*vv)
def proj(i, alpha):
    G = [[i['G'][a][b] for b in (1, 2, 3)] for a in (1, 2, 3)]
    import itertools
    def det(M): return (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    d = det(G); w = []
    for k in range(3):
        M = [r[:] for r in G]
        for r in range(3): M[r][k] = alpha[r]
        w.append(det(M)/d)
    return w
def a2c(a): return math.cos(math.pi*(1-a))
LAMS = [0.005*k for k in range(1, 121)]
GRID = [x*0.05 for x in range(-12, 13)]
def pick(cands, train, f, rate):
    best = None
    for c in cands:
        g = [gain(i, f(c)) for i in train]; r = sum(x > 1e-6 for x in g)/len(g); m = sum(g)/len(g)
        if r >= rate and (best is None or m > best[0]): best = (m, c)
    return best[1] if best else cands[0]
def summarize(test, f):
    g = [gain(i, f(i)) for i in test]; m = sum(g)/len(g); r = sum(x > 1e-6 for x in g)/len(g)
    return m, r, float(m > 0 and r >= 0.9), g
if __name__ == '__main__':
    train = load('data/instances/train.json'); test = load('eval/test/test_instances.json')
    for exp in ('logistic_delta_learning', 'teacher_pair_success_rate'):
        tr = [i for i in train if i['exp'] == exp]; te = [i for i in test if i['exp'] == exp]
        lt = sum(theorem_h(i) for i in tr)/len(tr)
        l_all = pick(LAMS, tr, lambda l: (1, l, -l), 1.0); l_95 = pick(LAMS, tr, lambda l: (1, l, -l), 0.95)
        ab95 = pick([(a, b) for a in GRID for b in GRID], tr, lambda c: (1, c[0], c[1]), 0.95)
        lpb = pick(LAMS, tr, lambda l: (1, -l, -l), 1.0); lpr = pick(LAMS, tr, lambda l: (1, 0, -l), 1.0); lib = pick(LAMS, tr, lambda l: (1, l, l), 1.0)
        def trip(i):
            G = i['G']; g0c, g0r, gcr = G[1][2], G[1][3], G[2][3]
            if min(g0c, g0r, gcr) <= 0: return (1, 0, 0)
            return proj(i, [math.sqrt(g0c*g0r/gcr), math.sqrt(g0c*gcr/g0r), math.sqrt(g0r*gcr/g0c)])
        cands = {
            'reference (theorem horizon %.4f)' % lt: lambda i: (1, lt, -lt),
            'weaker: quarter horizon': lambda i: (1, lt/4, -lt/4),
            'better: tuned horizon, all train improved (%.3f)' % l_all: lambda i: (1, l_all, -l_all),
            'better: tuned horizon, >=95%% train (%.3f)' % l_95: lambda i: (1, l_95, -l_95),
            'better: weighted pair objective %s' % (ab95,): lambda i: (1, ab95[0], ab95[1]),
            'sft chosen (same horizon)': lambda i: (1, lt, 0),
            'reverse delta': lambda i: (1, -lt, lt),
            'push away from both (%.3f)' % lpb: lambda i: (1, -lpb, -lpb),
            'push away from rejected (%.3f)' % lpr: lambda i: (1, 0, -lpr),
            'imitate both (%.3f)' % lib: lambda i: (1, lib, lib),
            'nominal projection 80/70/60': lambda i: proj(i, [a2c(.8), a2c(.7), a2c(.6)]),
            'nominal projection family means': lambda i: proj(i, [a2c(.81), a2c(.695), a2c(.58)]),
            'triplet projection': trip,
            'oracle projection': lambda i: proj(i, [i['G'][0][1], i['G'][0][2], i['G'][0][3]]),
        }
        print('==', exp, 'train', len(tr), 'test', len(te))
        ref = None
        for name, f in cands.items():
            m, r, ok, g = summarize(te, f)
            if ref is None: ref = g
            d = [x - y for x, y in zip(g, ref)]; md = sum(d)/len(d); se = (sum((x-md)**2 for x in d)/(len(d)-1)/len(d))**.5
            mt, rt, okt, _ = summarize(tr, f)
            print('  %-52s test gain %+.5f rate %.3f ok %d | paired diff %+.5f (se %.5f) | train gain %+.5f rate %.3f' % (name, m, r, ok, md, se, mt, rt))
        c1 = sum((i['G'][0][2]-i['G'][0][3]) - i['G'][0][1]*(i['G'][1][2]-i['G'][1][3]) > 0 for i in te)/len(te)
        imit = sum(i['G'][0][2] - i['G'][0][1]*i['G'][1][2] < 0 for i in te)/len(te)
        print('  context: C1 holds %.3f, imitation hurts %.3f' % (c1, imit))
