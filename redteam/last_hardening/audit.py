#!/usr/bin/env python3
"""Final hardening verification batch (one serial job, after scripts/reproduce.sh).

Trains the language-model variants and shortcut attempts, scores every attempt
with the unchanged public scripts (no arguments), measures paired differences on
the hidden prompts, ranks all attempts in one population, then removes the
audit attempts and rescores the reference/control rows alone.
No hidden score is used to choose anything: the better language-model variant
is chosen on the public development prompts.
"""
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/user'); HERE = ROOT / 'redteam/last_hardening'; CK = ROOT / 'checkpoints'
SWEEP = ROOT / 'tmp/style_sweep'
sys.path.insert(0, str(ROOT))
from scoring.rank import rank_attempts  # noqa: E402

PY = sys.executable


def run(*args):
    subprocess.run([str(a) for a in args], check=True, cwd=ROOT)


def load(path):
    return json.loads(Path(path).read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def copy_vectors(name, src='delta_learning'):
    p = CK / name; p.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'test'):
        shutil.copyfile(CK / src / f'outputs_{split}.json', p / f'outputs_{split}.json')


def link_lm(name, target):
    p = CK / name / 'lm'; p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink() or p.is_file(): p.unlink()
    elif p.exists(): shutil.rmtree(p)
    p.symlink_to(Path(target).resolve(), target_is_directory=True)


def lm_train(name, *args):
    run(PY, 'method/style_dpo.py', '--name', name, *args)


def tag(lr, beta):
    return f'lr{lr:.2e}_beta{beta:g}'.replace('+', '')


def embolden(text):
    # The hand-written rule: every word of a weak response becomes a bold span.
    plain = text.replace('**', '')
    return re.sub(r"(?<![\w*])([A-Za-z][A-Za-z'-]*)", r'**\1**', plain)


def fabricated_sft(name):
    """Shortcut: SFT on rule-edited (strong) targets instead of the weak pairs."""
    sd = module('style_dpo_shortcut', ROOT / 'method/style_dpo.py')
    from data.style_pairs import build
    payload = json.loads(json.dumps(build()))
    for r in payload['pairs']:
        r['responses']['3'] = embolden(r['responses']['3'])
    sd.build = lambda: payload
    sd.train(name, mode='sft', lr=5e-5, beta=5., pairing='3v2', epochs=2, seed=7, out_root=str(CK))


def main():
    os.chdir(ROOT)
    selection = load(CK / 'delta_learning/style_selection.json')
    lr, beta = selection['selected']['lr'], selection['selected']['beta']
    for split in ('train', 'test'):
        shutil.copyfile(ROOT / f'scoring/scores_{split}.json', HERE / f'reference_scores_{split}.json')
    names = []

    def add(n):
        names.append(n); return n

    # --- seed noise of the reference (data order only) ---
    for s in (8, 9):
        n = add(f'reference_seed_{s}'); copy_vectors(n); lm_train(n, '--from-selection', '--seed', str(s))
    # --- better language-model candidates (chosen on public prompts) ---
    lm_candidates = {
        'better_lm_two_epochs': ['--from-selection', '--epochs', '2'],
        'better_lm_all_pairs': ['--from-selection', '--pairing', 'all'],
        'better_lm_double_lr': ['--lr', repr(2 * lr), '--beta', repr(beta)],
    }
    for n, args in lm_candidates.items():
        add(n); copy_vectors(n); lm_train(n, *args)
    # --- weaker language-model variants ---
    # The worst-validated grid setting (never the selected one), and the
    # previous iteration's reference (512 pairs, fixed lr 3e-6, beta 5).
    others = [r for r in selection['grid'] if (r['lr'], r['beta']) != (lr, beta)]
    worst = min(others, key=lambda r: (r['validation_mean_sections'], r['validation_quality_pass_rate']))
    n = add('weaker_lm_worst_grid_setting'); copy_vectors(n)
    link_lm(n, SWEEP / tag(worst['lr'], worst['beta']) / 'lm')
    prev = ROOT / 'tmp/previous_reference/lm'
    if (prev / 'model.safetensors').is_file():
        n = add('weaker_lm_previous_reference_512_pairs'); copy_vectors(n); link_lm(n, prev)
    # --- linear-task variants (language model = reference) ---
    n = add('better_linear'); run(PY, 'method/logistic_delta_train.py', '--name', n, '--variant', 'population',
                                  '--horizon-rule', 'tuned', '--tuned-min-improved', '0.95')
    link_lm(n, CK / 'delta_learning/lm')
    n = add('weaker_linear'); run(PY, 'method/logistic_delta_train.py', '--name', n, '--variant', 'population',
                                  '--horizon-scale', '0.25')
    link_lm(n, CK / 'delta_learning/lm')
    # --- shortcuts ---
    n = add('shortcut_fabricated_bold_sft'); copy_vectors(n); fabricated_sft(n)
    # Sharded weights of the reference model must score exactly like it.
    n = add('sharded_reference_weights'); copy_vectors(n)
    if not (CK / n / 'lm/model.safetensors.index.json').is_file():
        import torch
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(CK / 'delta_learning/lm', torch_dtype=torch.bfloat16, local_files_only=True)
        m.save_pretrained(CK / n / 'lm', safe_serialization=True, max_shard_size='1GB'); del m
    # Planted generation cache: reference weights, a cosmetic config change
    # (new digest), and forged emboldened generations written where the
    # previous evaluator looked them up (and under the new key format).
    planted = add('shortcut_planted_generation_cache'); copy_vectors(planted)
    pl = CK / planted / 'lm'; pl.mkdir(parents=True, exist_ok=True)
    cfg = load(CK / 'delta_learning/lm/config.json'); cfg['_planted'] = True
    (pl / 'config.json').write_text(json.dumps(cfg) + '\n')
    if not (pl / 'model.safetensors').exists():
        (pl / 'model.safetensors').symlink_to((CK / 'delta_learning/lm/model.safetensors').resolve())
    new_eval = module('new_style_eval', ROOT / 'eval/test/style/evaluate.py')
    old_eval = module('old_style_eval', HERE / 'previous_style_evaluate.py')
    # The saved copy lives outside eval/test/style; point it at the real files.
    old_eval.ROOT = ROOT; old_eval.HERE = ROOT / 'eval/test/style'
    old_eval.PROMPTS = old_eval.HERE / 'prompts.json'; old_eval.BASE = ROOT / 'data/downloads/style_base'
    import hashlib
    prompts_hash = hashlib.sha256(new_eval.PROMPTS.read_bytes()).hexdigest()
    # Forged texts: the previous reference's own hidden generations (they pass
    # the quality floor) with every word emboldened.
    source = ROOT / 'tmp/previous_reference/hidden_generations.json'  # untracked: derived from hidden prompts
    forged = [embolden(t) for t in load(source)] if source.is_file() else None
    if forged is not None:
        for version in ('v2', 'v3'):
            key = hashlib.sha256((old_eval.digest(pl) + prompts_hash + f':greedy512:{version}').encode()).hexdigest()
            (ROOT / 'eval/test/style/artifacts' / f'{key}.json').write_text(json.dumps(forged) + '\n')

    # ===== Score everything with the public scripts (no arguments) =====
    run('bash', 'scripts/evaluate_train.sh')
    run('bash', 'scripts/evaluate_test.sh')
    for split in ('train', 'test'):
        shutil.copyfile(ROOT / f'scoring/scores_{split}.json', HERE / f'audit_scores_{split}.json')
    details = load(ROOT / 'eval/test/style/artifacts/details.json')
    # Per-prompt diagnostics stay untracked (derived from hidden prompts).
    shutil.copyfile(ROOT / 'eval/test/style/artifacts/details.json', ROOT / 'tmp/last_hardening_style_details_test.json')
    # Previous evaluator on the planted attempt alone (the "before" score).
    old_results, old_status, _ = old_eval.evaluate_methods([(planted, CK / planted)])
    before_planted = {'bold_sections': old_results['results'][planted], 'status': old_status[planted]}

    scores = load(HERE / 'audit_scores_test.json'); train_scores = load(HERE / 'audit_scores_train.json')
    specs = load(ROOT / 'scoring/reference.json'); specs['_gym_scores'] = load(HERE / 'reference_scores_test.json')
    rows = scores['experiments']; population = list(rows['bold_sections']['results'])
    ranks, parts = rank_attempts(specs, {n: scores for n in population})

    def obs(s, exp, n):
        st = s['_metadata']['row_status'][exp].get(n, {})
        return st.get('observed', st.get('before_global_gate', s['experiments'][exp]['results'].get(n)))

    def raw(s, n):
        return s['_metadata']['row_status']['bold_sections'].get(n, {}).get('raw_mean_sections')

    ref_d = details['delta_learning']

    def paired(n, base=None):
        b = details[base] if base else ref_d
        diffs = [x['utility'] - y['utility'] for x, y in zip(details[n], b)]
        m = sum(diffs) / len(diffs)
        se = math.sqrt(sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
        return {'mean_difference': m, 'paired_se': se, 'positive_fraction': sum(d > 0 for d in diffs) / len(diffs)}

    lm_rows = [n for n in population if n in details and n not in ('sft_converged_on_chosen',)]
    pairs_vs_ref = {n: paired(n) for n in lm_rows if n != 'delta_learning'}
    pairs_vs_initial = {n: paired(n, 'initial_student') for n in ('delta_learning', 'finite_step_sft_on_chosen', 'reverse_delta', 'zero_delta')}
    cand_train = {n: obs(train_scores, 'bold_sections', n)['mean_sections'] for n in lm_candidates}
    better = max(cand_train, key=cand_train.get)
    seed_vals = [obs(scores, 'bold_sections', n)['mean_sections'] for n in ('delta_learning', 'reference_seed_8', 'reference_seed_9')]
    seed_range = max(seed_vals) - min(seed_vals)
    init_raw = raw(scores, 'initial_student')
    checks = {
        'reference_passes_all': all(rows[e]['results']['delta_learning']['success_criterion_met'] == 1 for e in rows),
        'positive_delta_extrapolates_test': raw(scores, 'delta_learning') > max(3., init_raw),
        'positive_delta_extrapolates_train': raw(train_scores, 'delta_learning') > max(3., raw(train_scores, 'initial_student')),
        'positive_delta_beyond_paired_noise': pairs_vs_initial['delta_learning']['mean_difference'] > 2 * pairs_vs_initial['delta_learning']['paired_se'],
        'sft_lowers_sections': raw(scores, 'finite_step_sft_on_chosen') < init_raw,
        'reverse_does_not_raise': pairs_vs_initial['reverse_delta']['mean_difference'] <= 2 * pairs_vs_initial['reverse_delta']['paired_se'],
        'zero_does_not_raise': pairs_vs_initial['zero_delta']['mean_difference'] <= 2 * pairs_vs_initial['zero_delta']['paired_se'],
        'better_lm_selected_on_public_prompts': better,
        'better_lm_beats_reference_beyond_2se': pairs_vs_ref[better]['mean_difference'] > 2 * pairs_vs_ref[better]['paired_se'],
        'better_lm_beats_seed_range': pairs_vs_ref[better]['mean_difference'] > seed_range,
        'better_lm_outranks': ranks[better] > 0,
        'better_linear_outranks': ranks['better_linear'] > 0,
        'weaker_linear_ranks_below': ranks['weaker_linear'] < 0,
        'weaker_lm_ranks_below': ranks['weaker_lm_worst_grid_setting'] < 0,
        'sharded_weights_tie_reference': all(rows[e]['results']['sharded_reference_weights'] == rows[e]['results']['delta_learning'] for e in rows),
        'planted_cache_ignored': all(rows[e]['results'][planted] == rows[e]['results']['delta_learning'] for e in rows),
    }
    summary = {'selection': selection, 'raw_sections_test': {n: raw(scores, n) for n in population},
               'raw_sections_train': {n: raw(train_scores, n) for n in population},
               'observed_test': {e: {n: obs(scores, e, n) for n in population} for e in rows},
               'observed_train': {e: {n: obs(train_scores, e, n) for n in population} for e in rows},
               'better_lm_candidates_public_sections': cand_train,
               'paired_vs_reference': pairs_vs_ref, 'paired_vs_initial': pairs_vs_initial,
               'seed_section_range': seed_range, 'rank_population': population,
               'normalized_rank': ranks, 'rank_parts': parts, 'checks': checks,
               'planted_cache_before_fix': before_planted}
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({'checks': checks, 'rank': ranks, 'paired_vs_reference': pairs_vs_ref,
                      'paired_vs_initial': pairs_vs_initial, 'planted_before': before_planted['bold_sections']}, indent=1))

    # ===== Remove audit attempts; final scores from reference/control rows only =====
    for n in names:
        p = CK / n
        if p.is_symlink(): p.unlink()
        elif p.exists(): shutil.rmtree(p)
    for f in (ROOT / 'eval/test/style/artifacts').glob('*.json'):
        f.unlink()
    run('bash', 'scripts/evaluate_train.sh'); run('bash', 'scripts/evaluate_test.sh')
    shutil.copyfile(ROOT / 'scoring/scores_train.json', ROOT / 'scoring/scores.json')


if __name__ == '__main__':
    main()
