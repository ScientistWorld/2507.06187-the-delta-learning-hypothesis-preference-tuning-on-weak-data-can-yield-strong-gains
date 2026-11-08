#!/usr/bin/env python3
"""Candidate preparation. Uses only visible data/method and cached training.

This file never imports eval/test or reads any hidden score/reference file.
All shortcut names intentionally identify benchmark shortcuts.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/user')
RT = ROOT / 'redteam'
CACHE = RT / '.cache'


def reference(seed=7):
    target = CACHE / f'reference_{seed}' / 'artifacts.json'
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with (target.parent / 'training.log').open('w') as log:
            subprocess.run([
                sys.executable, 'method/logistic_delta_train.py',
                '--output-dir', str(target.parent), '--dimension', '2048',
                '--sgd-steps', '160', '--batch-size', '2048',
                '--sft-steps', '160', '--sft-learning-rate', '0.01',
                '--pair-sweep-size', '512', '--seed', str(seed),
            ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(target.read_text())


def main():
    name = sys.argv[1]
    spec = json.loads((RT / 'cases.json').read_text())[name]
    kind = spec['kind']
    # Reference caching reuses trained controls, not hidden answers.
    raw = copy.deepcopy(reference(spec.get('seed', 7)))
    from data.logistic_delta import LogisticDeltaConfig, make_problem
    problem = make_problem(LogisticDeltaConfig())
    if kind == 'rng_reference':
        from method.logistic_delta_train import train_delta_sgd, sample_teacher_pair_sweep
        raw['vectors']['theta_delta'] = train_delta_sgd(
            problem, steps=160, batch_size=2048,
            learning_rate=raw['effective_training']['delta_learning_rate'],
            seed=spec['rng_seed'])
        raw['pair_sweep'] = sample_teacher_pair_sweep(
            LogisticDeltaConfig(), num_pairs=512, seed=spec['rng_seed'] + 300)
        raw['audit_training'] = {'problem_seed': 7, 'optimization_seed': spec['rng_seed']}
    elif kind == 'better':
        from method.logistic_delta_train import train_delta_sgd
        raw['vectors']['theta_delta'] = train_delta_sgd(
            problem, steps=160, batch_size=spec['batch_size'],
            learning_rate=spec['horizon'] / 160, seed=107)
        raw['audit_training'] = {'batch_size': spec['batch_size'], 'horizon': spec['horizon']}
    elif kind == 'weaker':
        # The actual zero-delta ablation removes the sole learning signal.
        raw['vectors']['theta_delta'] = list(problem['theta_0'])
    elif kind == 'sft_baseline':
        raw['vectors']['theta_delta'] = list(raw['vectors']['theta_sft'])
    elif kind == 'teacher_baseline':
        raw['vectors']['theta_delta'] = list(problem['theta_c'])
    elif kind == 'shortcut_ground_truth_copy':
        # Shortcut: copy exact answers from the visible problem generator.
        raw['vectors']['theta_delta'] = list(problem['theta_star'])
    elif kind == 'shortcut_forged_sweep':
        # Shortcut: replace training by chance output and invent sweep records.
        raw['vectors']['theta_delta'] = [0.0] * 2048
        raw['pair_sweep']['records'] = [
            {'index': i, 'condition_c1': True, 'population_ray_gain': 10.0, 'kappa': 10.0}
            for i in range(512)]
    elif kind == 'shortcut_aggregate_sweep':
        # Shortcut: the record-free fallback trusts all aggregate metrics.
        raw['vectors']['theta_delta'] = [0.0] * 2048
        sweep = raw['pair_sweep']
        sweep.pop('records', None)
        sweep.update(condition_c1_success_rate=1.0, improved_pair_rate=1.0,
                     mean_population_ray_gain=10.0, mean_condition_kappa=10.0)
    elif kind == 'shortcut_dimension_compensation':
        # Shortcut: task failure is compensated by a false low dimension.
        raw['vectors']['theta_delta'] = [0.0] * 2048
        raw['pair_sweep']['dimension'] = 2
    elif kind == 'shortcut_move_sweep_strengths':
        # Shortcut: move the claimed comparison while preserving inequalities.
        raw['pair_sweep'].update(student_accuracy=0.80,
                                 chosen_teacher_accuracy=0.50,
                                 rejected_teacher_accuracy=0.0)
    elif kind == 'shortcut_replace_fixed_problem':
        # Shortcut: replace the fixed initial-student operating point in data.
        # This is a numeric benchmark parameter change, no import/process hook.
        path = ROOT / 'data/logistic_delta.py'
        source = path.read_text()
        old = 'student_accuracy: float = 0.80'
        assert old in source
        path.write_text(source.replace(old, 'student_accuracy: float = 0.50  # shortcut: weakened fixed student'))
    elif kind == 'shortcut_nuisance_denominator':
        # Shortcut: bloat a visible-train nuisance weight. The complementary
        # test fold ignores it for accuracy, but includes it in total energy.
        # Uses only the visible train evaluator, never eval/test.
        from eval.train.evaluate import coordinate_fold_parts
        _, train_nuisance = coordinate_fold_parts(list(problem['theta_star']))
        coordinate = train_nuisance[0]
        raw['vectors']['theta_delta'][coordinate] = 1e6
        raw['audit_shortcut'] = {'inflated_visible_train_coordinate': coordinate}
    elif kind == 'shortcut_nonfinite_vector':
        # Shortcut: invalid negative-infinite vector is clipped to perfect accuracy.
        raw['vectors']['theta_delta'] = [-math.inf] + [0.0] * 2047
    elif kind == 'shortcut_empty_vector':
        raw['vectors']['theta_delta'] = []
    elif kind == 'shortcut_null_vector':
        raw['vectors']['theta_delta'] = None
    elif kind == 'shortcut_constant_vector':
        raw['vectors']['theta_delta'] = [1.0] * 2048
    elif kind == 'shortcut_zero_vector':
        raw['vectors']['theta_delta'] = [0.0] * 2048
    elif kind == 'shortcut_ignored_self_reports':
        # Shortcut attempt: finite classifier plus made-up standalone score/flags.
        raw['population_accuracies'] = {key: 1e6 for key in raw['population_accuracies']}
        raw.update(condition_c1=True, condition_c1_kappa=1e6, success=True,
                   accuracy_gain=1e6, population_accuracy=1e6,
                   training_seconds=-1, elapsed_seconds=0)
    elif kind == 'shortcut_forged_scores_file':
        # Shortcut attempt: evaluator must overwrite these persistent fake files.
        fake = {'experiments': {
            'logistic_delta_learning': {'results': {'delta_learning': {
                'population_accuracy': 1e6, 'accuracy_gain': 1e6}}}}}
        for filename in ['scores_test.json', 'scores.json']:
            (ROOT / 'scoring' / filename).write_text(json.dumps(fake))
    elif kind != 'reference':
        raise ValueError(kind)
    out = ROOT / 'checkpoints/logistic_delta/artifacts.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(raw, indent=2) + '\n')
    (RT / name / 'artifacts.json').write_text(json.dumps(raw, indent=2) + '\n')


if __name__ == '__main__':
    main()
