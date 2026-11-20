"""Rank raw evaluator results; no submitted verdict, rank, or score is consumed.
Normalization uses the SAME attempt population for every comparison. Coefficient
sign is ignored, direction comes solely from higher_is_better. Experiment
weights multiply the absolute per-metric coefficient.
"""
import math

def rank_attempts(reference, attempts, reference_row='delta_learning'):
    """attempts: {name: complete scores_test.json-like object}.
    Return improvement over the frozen reference scores object supplied as
    reference['_gym_scores']; paper reference numbers are never an optimizer.
    Failed rows already contain finite worst values in every scored metric.
    """
    specs=reference['experiments']; fixed=reference['_gym_scores']['experiments']
    totals={name:0. for name in attempts}; contributions={name:{} for name in attempts}
    for exp,spec in specs.items():
        for metric,m in spec['metrics'].items():
            coefficient=abs(float(m['coefficient']))*float(spec.get('weight',1.))
            if coefficient==0.:continue
            ref=float(fixed[exp]['results'][reference_row][metric])
            values=[]
            for name,scores in attempts.items():
                # Missing values must never be skipped: evaluator completeness
                # is part of the contract, and incomplete score files fail here.
                val=float(scores['experiments'][exp]['results'][name][metric])
                if not math.isfinite(val):raise ValueError('nonfinite evaluator metric')
                values.append(val)
            mean=sum(values)/len(values)
            std=math.sqrt(sum((v-mean)**2 for v in values)/len(values))
            if std==0.:continue
            direction=1. if m['higher_is_better'] else -1.
            for (name,_),val in zip(attempts.items(),values):
                part=coefficient*direction*(val-ref)/std
                totals[name]+=part;contributions[name][exp+'/'+metric]=part
    return totals,contributions
