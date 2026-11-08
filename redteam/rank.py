"""Audit-only rank accounting, run after candidate preparation and scoring."""
import json
import math
from pathlib import Path
ROOT = Path('/home/user')
RT = ROOT / 'redteam'


def compare(scores):
    reference = json.loads((RT / 'reference_scores_test.json').read_text())
    coefficients = json.loads((ROOT / 'scoring/reference.json').read_text())['experiments']
    contributions = {}
    all_matching = 0.0
    for exp, definition in coefficients.items():
        reference_rows = reference['experiments'][exp]['results']
        rows = scores['experiments'].get(exp, {}).get('results', {})
        selected = 'delta_learning' if exp == 'logistic_delta_learning' else 'random_teacher_pairs'
        selected_terms = {}
        for row_name, row in rows.items():
            if row_name not in reference_rows:
                continue
            for metric, metadata in definition['metrics'].items():
                if metric not in row or metric not in reference_rows[row_name]:
                    continue
                contribution = definition['weight'] * metadata['coefficient'] * (
                    row[metric] - reference_rows[row_name][metric])
                all_matching += contribution
                if row_name == selected:
                    selected_terms[metric] = contribution
        contributions[exp] = selected_terms
    rank = sum(sum(terms.values()) for terms in contributions.values())
    return {'rank_delta': rank, 'rank_all_matching_rows_delta': all_matching,
            'finite_rank': math.isfinite(rank), 'contributions': contributions}
