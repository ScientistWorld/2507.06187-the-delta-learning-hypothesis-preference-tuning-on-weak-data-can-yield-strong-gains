# Problem Definition

## Research Question

Can a learner improve when the available supervision examples are individually weaker than the learner's current capability? The benchmark asks whether training signals can be extracted from weak data without requiring a teacher or dataset whose absolute quality exceeds the learner.

## Why It Matters

Strong supervision is often expensive, gated, or unavailable. A successful solution would make post-training useful in settings where only weak or noisy supervisors exist.

## Success Criteria

A successful system should improve the learner on the target task while using only supervision sources that are weaker than the initial learner. The evaluation must also verify the constraint that those supervision sources are indeed weaker, so improvements cannot be explained by simply imitating a stronger teacher.
