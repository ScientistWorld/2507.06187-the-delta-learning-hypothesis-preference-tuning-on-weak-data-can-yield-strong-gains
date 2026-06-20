# Research Direction

## Research Problem
The research direction is weak-supervision learning where the learner must extract improvement signal from supervision sources that are individually worse than the learner.

## Core Contribution
The central contribution to build on is learning from relative quality differences between weak sources, rather than relying on a single strong teacher or stronger labeled examples.

## Approach Scope
Work should remain within preference, contrastive, ranking, or delta-based weak-supervision methods. A scientist may change the preference objective, update rule, weighting, filtering, curriculum, or teacher-pair construction as long as the supervision sources remain weak under the benchmark constraints.

## Out of Bounds
- Training on labels from the ground-truth separator.
- Replacing the weak-teacher setup with a stronger teacher.
- Changing the benchmark into ordinary supervised learning on clean labels.
- Reporting improvements that come from altering the evaluator or weakening the teacher-accuracy constraints.
