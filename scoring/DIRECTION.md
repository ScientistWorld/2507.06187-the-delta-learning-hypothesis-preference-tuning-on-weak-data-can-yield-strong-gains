# Research Direction

## Research Problem
Weak-to-strong learning from paired weak supervision: extract improvement signal for a learner from two sources that are individually worse than it, one better than the other.

## Core Contribution
Learning from the relative quality difference between weak sources rather than from the absolute quality of any single source.

## Approach Scope
Preference, contrastive, ranking, or other pair-based weak-supervision methods. A scientist may change the training objective, update rule, step-size or stopping rule, weighting of the two sources, filtering, curriculum, or the use of more or fewer pseudo-labelled inputs, as long as supervision comes only from the provided weak sources.

Where the paper's method leaves room:
- its update is small (gains of a few tenths of a percentage point at the theory's training length) and a fixed training length overshoots on some instances;
- when the weak sources' errors are independent of the learner's, it discards useful signal from the worse source;
- when the better source shares more of the learner's error than the worse one, its update direction can amplify the learner's errors.

## Out of Bounds
- Using the ground-truth separator, clean labels or held-out scores to build or tune classifiers.
- Closed-form combinations of the learner and source vectors driven by assumed source accuracies (side information the setting does not provide), instead of learning from the pairs.
- Replacing the weak sources with stronger teachers or editing the instances.
- Altering the evaluator or the comparison rows.
