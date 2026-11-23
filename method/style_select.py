#!/usr/bin/env python3
"""Appendix G.3 hyperparameter selection for the Sec 3.1 reference.

The paper sweeps the DPO learning rate over {1e-7, 3e-7, 5e-7, 7e-7} and
beta over {5, 10} (one epoch, 16384 pairs = 512 optimizer steps) and keeps the
setting that is best on a held-out validation set. This benchmark has 1303
verified 3-vs-2 pairs (41 steps), so the learning-rate grid is scaled by the
ratio of optimizer steps (512/41 ~= 12.5), keeping the paper's grid shape:
lr in {1.25e-6, 3.75e-6, 6.25e-6, 8.75e-6}, beta in {5, 10}.

Validation uses only the public development prompts (data/style/train_prompts.json)
through the public train evaluator; the selected model is written to
checkpoints/<name>/lm and the sweep record to checkpoints/<name>/style_selection.json.
Sweep candidates are trained under tmp/style_sweep/ (not scored as methods).
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'tmp' / 'style_sweep'
LRS = (1.25e-6, 3.75e-6, 6.25e-6, 8.75e-6)
BETAS = (5., 10.)


def visible_scores(candidates):
    spec = importlib.util.spec_from_file_location('public_style_eval', ROOT / 'eval/train/style/evaluate.py')
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    results, status, _ = ev.evaluate_methods(candidates)
    return results['results'], status


def tag(lr, beta):
    return f'lr{lr:.2e}_beta{beta:g}'.replace('+', '')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='delta_learning')
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    grid = [(lr, beta) for beta in BETAS for lr in LRS]
    for lr, beta in grid:
        subprocess.run([sys.executable, str(ROOT / 'method/style_dpo.py'), '--name', tag(lr, beta), '--lr', repr(lr),
                        '--beta', repr(beta), '--seed', str(a.seed), '--out-root', str(WORK)], check=True, cwd=ROOT)
    scores, status = visible_scores([(tag(lr, beta), WORK / tag(lr, beta)) for lr, beta in grid])
    table = []
    for lr, beta in grid:
        row = scores[tag(lr, beta)]
        table.append({'lr': lr, 'beta': beta, 'validation_mean_sections': row['mean_sections'],
                      'validation_quality_pass_rate': row['quality_pass_rate'],
                      'validation_raw_sections': status[tag(lr, beta)].get('raw_mean_sections')})
    # Best validation section count among settings that keep the quality
    # floor; ties go to the smaller update.
    best = max(table, key=lambda r: (r['validation_mean_sections'], r['validation_quality_pass_rate'], -r['lr'], -r['beta']))
    dest = ROOT / 'checkpoints' / a.name / 'lm'
    if dest.is_symlink() or dest.is_file(): dest.unlink()
    elif dest.exists(): shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(WORK / tag(best['lr'], best['beta']) / 'lm', dest)
    record = {'procedure': 'Appendix G.3: one-epoch DPO grid, best on held-out validation prompts (public development split)',
              'grid': table, 'selected': {'lr': best['lr'], 'beta': best['beta'], 'pairing': '3v2', 'epochs': 1, 'seed': a.seed}}
    (ROOT / 'checkpoints' / a.name / 'style_selection.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
