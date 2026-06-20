# Paper's Method

## Key Contribution

The paper formulates the delta learning hypothesis: paired weak examples can provide an improvement direction through their relative quality gap, even when neither example is strong enough to improve a learner by direct imitation.

## Approach

In the language-model experiments, the paper constructs preference pairs where the chosen response comes from a weak model and the rejected response comes from an even weaker model. It then preference-tunes the learner with DPO, comparing against supervised finetuning on the chosen weak responses and against reversed or zero-delta controls.

This reproduction first implements the paper's Section 6 logistic-regression version of the same computation. A stronger initial student, a weak chosen teacher, and a weaker rejected teacher are represented by high-dimensional linear separators. For each Gaussian input, the teachers produce pseudo-labels. The learner is updated with the paper's preference loss, whose stochastic gradient is proportional to `(chosen_label - rejected_label) * x`, pushing toward the stronger weak teacher and away from the weaker one.

The implementation also samples random teacher pairs at the paper's Remark 6.2 strengths (80% student, 70% chosen teacher, 60% rejected teacher) to estimate how often Condition C1 holds in high dimension, matching the corollary that most such pairs are useful.

## Main Claims

Primary claim: a learner can improve from a quality delta between weak and weaker supervision sources, without observing individually stronger examples.

Constraint claim: direct supervised training on the weak chosen examples is not sufficient and can hurt when the chosen teacher is weaker than the learner.

Secondary claims in the full paper include the phenomenon on controlled bold-section generation, semantic weak-vs-weaker LLM outputs, and large-scale Tulu-style post-training.
