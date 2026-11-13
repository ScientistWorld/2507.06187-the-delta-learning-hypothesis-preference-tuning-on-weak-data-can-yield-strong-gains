"""Family sampler v2: clean loadings, rejected floor, optional ordering slack."""
import math, random
from geom import bartlett, add, unit, dot, a2c, K, D

def sample2(rng, fam):
    s = rng.uniform(*fam['student'])
    c = s - rng.uniform(fam['chosen_gap'][0], min(fam['chosen_gap'][1], s - fam['rejected_gap'][0] - 0.55))
    r = c - rng.uniform(fam['rejected_gap'][0], min(fam['rejected_gap'][1], c - 0.55))
    x, y = rng.uniform(*fam['rho']), rng.uniform(*fam['rho'])
    if rng.random() < fam.get('p_independent', 0.0):
        x = y = 0.0
    rho_c, rho_r = (min(x, y), max(x, y)) if fam.get('ordered', True) else (x, y)
    mu_c, mu_r = rng.uniform(*fam['mu']), rng.uniform(*fam['mu'])
    dirs = bartlett(rng, 4, D - 1)
    emb = lambda v: [0.0] + v + [0.0]*(K - 5)
    u0, m, wc, wr = [emb(v) for v in dirs]
    e0 = [1.0] + [0.0]*(K-1)
    a0, ac, ar = a2c(s), a2c(c), a2c(r)
    th0 = add((a0, e0), (math.sqrt(1-a0*a0), u0))
    def src(a, rho, mu, w):
        mu = min(mu, math.sqrt(max(0.0, 1 - rho*rho)))
        rest = math.sqrt(max(0.0, 1 - rho*rho - mu*mu))
        e = unit(add((rho, u0), (mu, m), (rest, w)))
        return add((a, e0), (math.sqrt(1-a*a), e))
    return dict(th0=th0, thc=src(ac, rho_c, mu_c, wc), thr=src(ar, rho_r, mu_r, wr), s=s, c=c, r=r)
