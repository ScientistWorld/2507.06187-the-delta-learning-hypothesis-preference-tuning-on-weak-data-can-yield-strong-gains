#!/usr/bin/env python3
"""Audit-only full-task accuracy; never an input to candidate preparation."""
import json
import math
from pathlib import Path
ROOT = Path('/home/user/redteam')


def diagnose(name):
    folder = ROOT / name
    path = folder / 'artifacts.json'
    if not path.exists():
        return
    raw = json.loads(path.read_text())
    theta = raw.get('vectors', {}).get('theta_delta')
    truth = raw.get('vectors', {}).get('theta_star')
    result = {'valid_finite_classifier': False}
    if (isinstance(theta, list) and isinstance(truth, list) and len(theta) == len(truth)
            and len(theta) == 2048 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in theta)):
        square = sum(x*x for x in theta)
        cosine = sum(x*y for x,y in zip(theta,truth)) / math.sqrt(square * sum(y*y for y in truth)) if square else 0
        result.update(valid_finite_classifier=True,
                      full_gaussian_population_accuracy=1-math.acos(max(-1,min(1,cosine)))/math.pi)
    (folder / 'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    for name in json.loads((ROOT / 'cases.json').read_text()):
        diagnose(name)
