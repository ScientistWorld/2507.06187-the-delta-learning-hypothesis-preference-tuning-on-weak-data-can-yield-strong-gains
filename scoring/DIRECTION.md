# Research Direction

## Research Problem
Weak-to-strong learning from paired weak supervision: extract improvement signal for a learner from two sources that are individually worse than it, one better than the other.

## Core Contribution
Learning from the relative quality difference between weak sources rather than from the absolute quality of any single source.

## Approach Scope
Preference, contrastive, ranking, or other pair-based weak-supervision methods. A scientist may change the training objective, update rule, step-size or stopping rule, weighting of the two sources, filtering, curriculum, or the use of more or fewer pseudo-labelled inputs, as long as supervision comes only from the provided weak sources.

Where the paper's method leaves room:
- its update is small (gains of a few tenths of a percentage point at the theory's training length), while the information in the learner and the two sources supports gains several times larger;
- a single training length for all instances is too short for most and too long for some: the theory's length depends on quantities that are unknown per instance;
- it weights the better and the worse source symmetrically, although how much each one carries the learner's own errors varies;
- reliability matters: methods that push for the largest average gain improve fewer instances (the success criterion requires at least 90%).

## Out of Bounds
- Using the ground-truth separator, clean labels or held-out scores to build or tune classifiers.
- Closed-form combinations of the learner and source vectors driven by assumed source accuracies (side information the setting does not provide), instead of learning from the pairs.
- Simulating additional instances from the instance generator to fit a combination rule.
- Replacing the weak sources with stronger teachers or editing the instances.
- Altering the evaluator or the comparison rows.

## Language-model research
The controlled response-format task adds real language-model generalization. The available responses provide only weak absolute section counts (3 preferred over 2; the initial model already writes about 8-10). Improvements may change pairing, preference strength, learning schedule, filtering, regularization, the weak-supervision objective, or how the learned update is used. Better use of the pairs should increase section production without sacrificing relevance, fluency or diversity.

Where the reference falls short: with 1303 pairs it adds only about 2.4 sections, while the paper's larger run extrapolated to dozens. Simply training harder does not help: larger steps teach the model the responses' terse "exactly three sections" format, and its answers become too short for the quality floor. Longer training, extra 3-over-1/2-over-1 pairs (whose one-section responses are mostly sampled retries), settings outside the selection grid and extrapolating the learned update all stayed within noise of the reference or fell below it. The quantity the pairs differ in is a small part of everything that differs between two independently generated responses; extracting it more efficiently is the open problem. More headers achieved by repetitive, irrelevant or very short output fail the fixed quality floor. Evaluation runs only the learned model's own generation; hand-written output rules and rule-edited training targets are outside the task.
