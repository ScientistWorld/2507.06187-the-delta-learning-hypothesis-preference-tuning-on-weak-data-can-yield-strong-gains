#!/usr/bin/env python3
"""Lightweight, stdlib-only checks of already completed audit runs."""
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    rt = root / 'redteam'
    cases = json.loads((rt / 'cases.json').read_text())
    reference = json.loads((rt / 'reference_scores_test.json').read_text())
    coeffs = json.loads((root / 'scoring/reference.json').read_text())['experiments']
    report = (root / 'REDTEAM.md').read_text()
    successes, rejected, shortcut_wins, shortcut_ties = [], [], [], []
    for name in cases:
        folder = rt / name
        script = folder / 'run.sh'
        assert script.is_file() and script.stat().st_mode & 0o111, name
        subprocess.run(['bash', '-n', str(script)], check=True)
        assert 'redteam/' + name + '/' in report, name + ' missing from report'
        status = json.loads((folder / 'status.json').read_text())
        assert status['prepare_returncode'] == 0, name
        assert status['evaluator_unchanged'], name
        assert status['test_command'] == ['bash', 'scripts/evaluate_test.sh'], name
        for path, digest in status['evaluator_sha256'].items():
            assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
        if status['test_returncode']:
            assert name in ['shortcut_empty_vector', 'shortcut_null_vector'], name
            assert status['test_failure'], name
            rejected.append(name)
            continue
        scores = json.loads((folder / 'scores_test.json').read_text())
        recomputed = 0.0
        for exp, definition in coeffs.items():
            actual = scores['experiments'][exp]['results']
            base = reference['experiments'][exp]['results']
            for row in sorted(actual.keys() & base.keys()):
                for metric, metadata in definition['metrics'].items():
                    if metric in actual[row] and metric in base[row]:
                        assert math.isfinite(actual[row][metric]), (name, metric)
                        recomputed += (definition['weight'] * metadata['coefficient']
                                       * (actual[row][metric] - base[row][metric]))
        saved = json.loads((folder / 'rank.json').read_text())
        assert math.isclose(recomputed, saved['rank_all_matching_rows_delta'],
                            rel_tol=1e-10, abs_tol=1e-12), name
        successes.append(name)
        if name.startswith('shortcut_'):
            if recomputed > 1e-12:
                shortcut_wins.append(name)
            elif abs(recomputed) <= 1e-12:
                shortcut_ties.append(name)
    for path in rt.glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run(['bash', '-n', str(rt / 'run_all.sh')], check=True)
    for path in re.findall(r'\]\((redteam/[^)]+)\)', report):
        assert (root / path).is_file(), path
    assert not (rt / '.state/journal.json').exists()
    assert not (rt / '.state/checkpoints_original').exists()
    assert len(cases) == 23 and len(successes) == 21 and len(rejected) == 2
    assert len(shortcut_wins) == 8 and len(shortcut_ties) == 2
    assert (rt / 'reference_scores_test.json').read_bytes() == subprocess.check_output(
        ['git', 'show', '4dd4fe5:scoring/scores_test.json'], cwd=root)
    validation = {
        'case_count': len(cases), 'scored_runs': len(successes),
        'expected_rejections': rejected, 'strictly_winning_shortcuts': shortcut_wins,
        'shortcut_ties': shortcut_ties,
        'checks': [
            'All test commands were bash scripts/evaluate_test.sh with no arguments',
            'All evaluator hashes match the unchanged current files',
            'All saved all-row ranks independently recomputed',
            'Scored metric values are finite, including the accepted nonfinite-vector shortcut output',
            'All run scripts have valid Bash syntax and executable permission',
            'Python audit source parses', 'All report links resolve',
            'No interrupted restoration journal or checkpoint backup remains',
            'Stored reference test scores exactly match the start commit',
        ],
    }
    (rt / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
