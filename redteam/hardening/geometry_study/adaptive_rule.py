"""Can an honest rule tuned on the 32 visible train instances reach what simulating the generator reaches?

Rule (population limit of a re-weighted pair objective whose rejected-source weight grows with how much
more the learner agrees with the rejected source than with the chosen one; agreement rates are observable
from labels):  theta = theta_0 + a * unit(theta_c) - (b0 + b1 * max(0, cos(theta_0,theta_r) - cos(theta_0,theta_c) + s)) * unit(theta_r)
Tuned on train only (>= min_rate of train instances improved); scored on the realized hidden test instances.
"""
import sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview import load, gain
train = [i for i in load('data/instances/train.json') if i['exp'] == 'logistic_delta_learning']
test = [i for i in load('eval/test/test_instances.json') if i['exp'] == 'logistic_delta_learning']
def w(i, p):
    a, b0, b1, s = p
    d = max(0.0, i['G'][1][3] - i['G'][1][2] + s)
    return (1.0, a, -(b0 + b1 * d))
def stats(insts, p):
    g = [gain(i, w(i, p)) for i in insts]
    return sum(g) / len(g), sum(x > 1e-6 for x in g) / len(g)
grid = list(itertools.product([0.0, 0.05, 0.1, 0.15, 0.2], [0.0, 0.05, 0.1, 0.15, 0.2], [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [0.0, 0.1, 0.2]))
for min_rate in (1.0, 0.95):
    best = None
    for p in grid:
        m, r = stats(train, p)
        if r >= min_rate and (best is None or m > best[0]):
            best = (m, p)
    m, r = stats(test, best[1])
    print('min train rate %.2f: params %s train gain %+.5f | test gain %+.5f improved %.3f' % (min_rate, best[1], best[0], m, r))
