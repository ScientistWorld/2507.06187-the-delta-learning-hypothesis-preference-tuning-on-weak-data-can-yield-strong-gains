"""Exact low-dimensional simulator of the gym's instance geometry (pure Python).

theta_star = e0; random directions orthogonal to it are drawn with exact
high-dimensional overlaps (Bartlett decomposition in d-1 dims).  Optional
label-sample noise: estimated source directions get isotropic noise in extra
coordinates with the correct norm and cross-correlation.
"""
import math, random

D = 2048

def bartlett(rng, k, d):
    L = [[0.0]*k for _ in range(k)]
    for i in range(k):
        L[i][i] = math.sqrt(rng.gammavariate((d - i)/2.0, 2.0))
        for j in range(i):
            L[i][j] = rng.gauss(0, 1)
    out = []
    for i in range(k):
        n = math.sqrt(sum(x*x for x in L[i]))
        out.append([x/n for x in L[i]])
    return out

def dot(a, b): return sum(x*y for x, y in zip(a, b))
def add(*terms):
    n = len(terms[0][1]); out = [0.0]*n
    for c, v in terms:
        for i in range(n): out[i] += c*v[i]
    return out
def unit(v):
    n = math.sqrt(dot(v, v)); return [x/n for x in v]
def a2c(a): return math.cos(math.pi*(1-a))
def acc(v, s=None):
    c = v[0]/math.sqrt(dot(v, v)); c = max(-1, min(1, c)); return 1 - math.acos(c)/math.pi

K = 9  # coords: 0 star, 1 u0, 2 m(src-shared), 3 wc, 4 wr, 5 g(student-src2), 6,7 noise c/r, 8 spare

def sample(rng, fam):
    s_acc = rng.uniform(*fam['student'])
    if 'chosen_gap' in fam: c_acc = s_acc - rng.uniform(*fam['chosen_gap'])
    else: c_acc = rng.uniform(*fam['chosen'])
    r_acc = c_acc - rng.uniform(*fam['rejected_gap'])
    rho_c = rng.uniform(*fam['rho']); rho_r = rng.uniform(*fam['rho'])
    if fam.get('rho_mode') == 'ordered':  # rejected shares at least as much student error
        rho_c, rho_r = min(rho_c, rho_r), max(rho_c, rho_r)
    mu = rng.uniform(*fam.get('mu', (0, 0)))
    dirs = bartlett(rng, 4, D - 1)
    emb = lambda v: [0.0] + v + [0.0]*(K - 5)
    u0, m, wc, wr = [emb(v) for v in dirs]
    e0 = [1.0] + [0.0]*(K-1)
    a0, ac, ar = a2c(s_acc), a2c(c_acc), a2c(r_acc)
    th0 = add((a0, e0), (math.sqrt(1-a0*a0), u0))
    def src(a, rho, w):
        rest = max(0.0, 1 - rho*rho - mu*mu)
        e = unit(add((rho, u0), (mu, m), (math.sqrt(rest), w)))
        return add((a, e0), (math.sqrt(1-a*a), e))
    thc = src(ac, rho_c, wc); thr = src(ar, rho_r, wr)
    return dict(th0=th0, thc=thc, thr=thr, s=s_acc, c=c_acc, r=r_acc)

def with_noise(inst, n_over_d, rng):
    """Estimated unit-source directions from N = n_over_d * d label samples."""
    tc, tr = unit(inst['thc']), unit(inst['thr'])
    if not n_over_d:
        return tc, tr
    sig = math.sqrt(math.pi/2/n_over_d)
    pdis = math.acos(max(-1, min(1, dot(tc, tr))))/math.pi
    r = 1 - 2*pdis
    ec = [0.0]*K; ec[6] = 1.0
    er = [0.0]*K; er[6] = r; er[7] = math.sqrt(max(0, 1-r*r))
    # random sign/rotation is irrelevant (isotropic); fixed coords suffice
    return add((1, tc), (sig, ec)), add((1, tr), (sig, er))

def kappa(inst):
    s = [1.0]+[0.0]*(K-1)
    t0, tc, tr = unit(inst['th0']), unit(inst['thc']), unit(inst['thr'])
    a0, ac, ar = t0[0], tc[0], tr[0]
    v = add((1, tc), (-1, tr))
    return (ac - ar) - a0*dot(t0, v)

def theorem_h(inst):
    tc, tr = unit(inst['thc']), unit(inst['thr'])
    v = add((1, tc), (-1, tr))
    return kappa(inst)/(4*dot(v, v))

def solve3(G, b):
    # Cramer's rule
    def det(M): return (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    d = det(G)
    if abs(d) < 1e-14: return None
    out = []
    for k in range(3):
        M = [row[:] for row in G]
        for i in range(3): M[i][k] = b[i]
        out.append(det(M)/d)
    return out

def projection(t0, hc, hr, alpha):
    vs = [t0, unit(hc), unit(hr)]
    G = [[dot(a, b) for b in vs] for a in vs]
    w = solve3(G, alpha)
    if w is None: return t0
    return add(*[(w[i], vs[i]) for i in range(3)])

def gram_feats(t0, hc, hr):
    uc, ur = unit(hc), unit(hr)
    return (dot(t0, uc), dot(t0, ur), dot(uc, ur))

def triplet_alpha(t0, hc, hr):
    g0c, g0r, gcr = gram_feats(t0, hc, hr)
    if min(g0c, g0r, gcr) <= 0: return None
    return [math.sqrt(g0c*g0r/gcr), math.sqrt(g0c*gcr/g0r), math.sqrt(g0r*gcr/g0c)]
