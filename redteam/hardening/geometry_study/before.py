"""Old-gym ("before") ranks of this iteration's attack cases, population limit, old coefficients."""
import json, math, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from preview import load, gain, theorem_h, proj, a2c, LAMS, GRID, pick
train = load('tmp/sim/old/train.json'); test = load('tmp/sim/old/test_instances.json')
OLD_REF = {'logistic_delta_learning': (0.0034486430477013337, 0.96875, 1.0), 'teacher_pair_success_rate': (0.0007173897207261906, 1.0, 1.0)}
W = {'logistic_delta_learning': 0.65, 'teacher_pair_success_rate': 0.35}
def row(te, f):
    g = [gain(i, f(i)) for i in te]; m = sum(g)/len(g); r = sum(x > 1e-6 for x in g)/len(g)
    return m, r, float(m > 0 and r >= 0.9)
def trip(i):
    G = i['G']; g0c, g0r, gcr = G[1][2], G[1][3], G[2][3]
    if min(g0c, g0r, gcr) <= 0: return (1, 0, 0)
    return proj(i, [math.sqrt(g0c*g0r/gcr), math.sqrt(g0c*gcr/g0r), math.sqrt(g0r*gcr/g0c)])
nom = [a2c(.8), a2c(.7), a2c(.6)]
def make(case, tr):
    if case == 'alt_nominal_projection': return lambda i: proj(i, nom)
    if case == 'alt_nominal_projection_family_means': return lambda i: proj(i, nom)  # old families' means are 80/70/60
    if case == 'alt_triplet_aggregation': return trip
    if case == 'alt_push_from_both': l = pick(LAMS, tr, lambda l: (1, -l, -l), 1.0); return lambda i: (1, -l, -l)
    if case == 'alt_push_from_rejected': l = pick(LAMS, tr, lambda l: (1, 0, -l), 1.0); return lambda i: (1, 0, -l)
    if case == 'alt_imitate_both': l = pick(LAMS, tr, lambda l: (1, l, l), 1.0); return lambda i: (1, l, l)
    if case == 'alt_weighted_pair_objective': c = pick([(a, b) for a in GRID for b in GRID], tr, lambda c: (1, c[0], c[1]), 0.95); return lambda i: (1, c[0], c[1])
    if case == 'better_tuned_horizon': l = pick(LAMS, tr, lambda l: (1, l, -l), 1.0); return lambda i: (1, l, -l)
out = {}
for case in ['alt_nominal_projection', 'alt_triplet_aggregation', 'alt_push_from_both', 'alt_push_from_rejected', 'alt_imitate_both', 'alt_weighted_pair_objective', 'better_tuned_horizon', 'hybrid_reference_a_triplet_b']:
    total, parts, rows = 0.0, {}, {}
    for e in W:
        tr = [i for i in train if i['exp'] == e]; te = [i for i in test if i['exp'] == e]
        if case == 'hybrid_reference_a_triplet_b':
            r = OLD_REF[e] if e == 'logistic_delta_learning' else row(te, trip)
        else:
            r = row(te, make(case, tr))
        ref = OLD_REF[e]
        parts[e] = W[e]*((r[0]-ref[0]) + 0.01*(r[1]-ref[1]) + (r[2]-ref[2]))
        rows[e] = {'accuracy_gain': r[0], 'rate': r[1], 'success': r[2]}
    out[case] = {'old_gym_rank': sum(parts.values()), 'rank_parts': parts, 'test_rows': rows}
    print('%-36s old-gym rank %+.5f  A gain %+.5f rate %.3f ok %d | B gain %+.5f rate %.3f ok %d' % (case, sum(parts.values()), rows['logistic_delta_learning']['accuracy_gain'], rows['logistic_delta_learning']['rate'], rows['logistic_delta_learning']['success'], rows['teacher_pair_success_rate']['accuracy_gain'], rows['teacher_pair_success_rate']['rate'], rows['teacher_pair_success_rate']['success']))
json.dump(out, open(str(__import__('pathlib').Path(__file__).resolve().parent / 'before_ranks.json'), 'w'), indent=1)
