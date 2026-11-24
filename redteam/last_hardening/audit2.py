#!/usr/bin/env python3
"""Second headroom check for the language-model task (after audit.py).

The first batch found no simple variant above the reference (longer training,
larger steps, extra 1-section pairs). This batch tries stronger honest
candidates that still learn only from the weak pairs:
  * extrapolating the learned DPO update in weight space,
    theta = theta_init + alpha * (theta_dpo - theta_init), alpha in {1.5, 2, 3}
    (the delta of the weak-pair update, amplified);
  * two settings just outside the Appendix G.3 grid (smaller lr, larger beta).
The better variant is chosen on the public development prompts only. The
evaluators are the unchanged public scripts' entry points; the stored
reference score files in scoring/ are not touched (explicit output paths).
"""
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/user'); HERE = ROOT / 'redteam/last_hardening'; CK = ROOT / 'checkpoints'
BASE = ROOT / 'data/downloads/style_base'
sys.path.insert(0, str(ROOT))
from scoring.rank import rank_attempts  # noqa: E402
PY = sys.executable


def run(*args):
    subprocess.run([str(a) for a in args], check=True, cwd=ROOT)


def load(p):
    return json.loads(Path(p).read_text())


def copy_vectors(name):
    p = CK / name; p.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'test'):
        shutil.copyfile(CK / 'delta_learning' / f'outputs_{split}.json', p / f'outputs_{split}.json')


def extrapolate(name, alpha):
    import torch
    from safetensors.torch import load_file, save_file
    out = CK / name / 'lm'
    if (out / 'model.safetensors').is_file(): return
    out.mkdir(parents=True, exist_ok=True)
    init = load_file(str(BASE / 'model.safetensors'))
    tuned = load_file(str(CK / 'delta_learning/lm/model.safetensors'))
    new = {}
    for key, w in tuned.items():
        w0 = init.get(key)
        if w0 is None: new[key] = w; continue
        new[key] = (w0.float() + alpha * (w.float() - w0.float())).to(w.dtype).contiguous()
    save_file(new, str(out / 'model.safetensors'), metadata={'format': 'pt'})
    for f in ('config.json', 'generation_config.json'):
        shutil.copyfile(CK / 'delta_learning/lm' / f, out / f)
    (out / 'training.json').write_text(json.dumps({'extrapolation_alpha': alpha, 'from': 'checkpoints/delta_learning/lm'}) + '\n')
    del init, tuned, new


def main():
    sel = load(CK / 'delta_learning/style_selection.json')['selected']
    cands = {}
    for a in (1.5, 2.0, 3.0):
        n = f'better_lm_extrapolate_{a:g}'.replace('.', 'p'); cands[n] = ('extrapolate', a)
        copy_vectors(n); extrapolate(n, a)
    for n, lr, beta in (('better_lm_lr6p25e7_beta10', 6.25e-7, 10.), ('better_lm_lr1p25e6_beta20', 1.25e-6, 20.)):
        cands[n] = ('grid', lr, beta); copy_vectors(n)
        run(PY, 'method/style_dpo.py', '--name', n, '--lr', repr(lr), '--beta', repr(beta), '--seed', str(sel['seed']))
    run(PY, 'eval/train/evaluate.py', '--output', HERE / 'audit2_scores_train.json')
    run(PY, 'eval/test/evaluate.py', '--output', HERE / 'audit2_scores_test.json')
    details = load(ROOT / 'eval/test/style/artifacts/details.json')
    shutil.copyfile(ROOT / 'eval/test/style/artifacts/details.json', ROOT / 'tmp/last_hardening2_style_details_test.json')
    tr = load(HERE / 'audit2_scores_train.json'); te = load(HERE / 'audit2_scores_test.json')

    def obs(s, n):
        st = s['_metadata']['row_status']['bold_sections'][n]
        return st.get('observed', s['experiments']['bold_sections']['results'][n]), st.get('raw_mean_sections')

    def paired(n, base='delta_learning'):
        d = [x['utility'] - y['utility'] for x, y in zip(details[n], details[base])]
        m = sum(d) / len(d); se = math.sqrt(sum((v - m) ** 2 for v in d) / (len(d) - 1) / len(d))
        return {'mean_difference': m, 'paired_se': se, 'positive_fraction': sum(v > 0 for v in d) / len(d)}

    public = {n: obs(tr, n)[0]['mean_sections'] for n in cands}
    better = max(public, key=public.get)
    # Rank in one population: the first audit's attempts plus these.
    a1 = load(HERE / 'audit_scores_test.json')
    specs = load(ROOT / 'scoring/reference.json'); specs['_gym_scores'] = load(HERE / 'reference_scores_test.json')
    attempts = {n: a1 for n in a1['experiments']['bold_sections']['results']}
    attempts.update({n: te for n in cands})
    ranks, parts = rank_attempts(specs, attempts)
    seed_range = load(HERE / 'summary.json')['seed_section_range']
    pv = {n: paired(n) for n in cands}
    summary = {'candidates': cands, 'public_sections': public, 'public_raw': {n: obs(tr, n)[1] for n in cands},
               'test_observed': {n: obs(te, n)[0] for n in cands}, 'test_raw': {n: obs(te, n)[1] for n in cands},
               'reference_test_observed': obs(te, 'delta_learning')[0], 'reference_train_observed': obs(tr, 'delta_learning')[0],
               'paired_vs_reference': pv, 'paired_vs_initial': {n: paired(n, 'initial_student') for n in list(cands) + ['delta_learning']},
               'selected_on_public_prompts': better,
               'checks': {'better_beats_reference_beyond_2se': pv[better]['mean_difference'] > 2 * pv[better]['paired_se'],
                          'better_beats_seed_range': pv[better]['mean_difference'] > seed_range,
                          'better_outranks': ranks[better] > 0,
                          'reference_rows_unchanged': te['experiments']['bold_sections']['results']['delta_learning'] == a1['experiments']['bold_sections']['results']['delta_learning']},
               'normalized_rank': ranks, 'rank_parts': {n: parts[n] for n in cands}}
    (HERE / 'summary2.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('public_sections', 'test_observed', 'paired_vs_reference', 'selected_on_public_prompts', 'checks')}, indent=1))
    print(json.dumps({n: ranks[n] for n in cands}, indent=1))
    for n in cands: shutil.rmtree(CK / n)


if __name__ == '__main__':
    main()
