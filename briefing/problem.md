# Problem Definition

## Research Question

Can a learner improve when every supervision source available to it is individually weaker than the learner itself? The benchmark asks whether useful training signal can be extracted from two weak pseudo-labelling sources — one known to be better than the other, both worse than the learner — without access to any stronger teacher or to clean labels.

## Why It Matters

Strong supervision is often expensive, gated, or unavailable. If weak sources can still improve a stronger model, post-training becomes possible where only weak or noisy supervisors exist.

## The Setting

Binary linear classification with Gaussian inputs `x ~ N(0, I_d)`, `d = 2048`, and labels `y = 1{<theta_star, x> >= 0}` from an unknown ground-truth separator. Each problem instance provides:

- an initial learner `theta_0` (a linear classifier, roughly 70–92% accurate),
- a better weak source `theta_c` and a worse weak source `theta_r` (linear classifiers, both less accurate than the learner, `theta_c` more accurate than `theta_r`). They can label any number of fresh Gaussian inputs; for each input the `theta_c` label is the one to be preferred over the `theta_r` label.

The learner's task is to output an improved classifier for every instance. The ground truth `theta_star` and each instance's exact accuracies are not available (train instances include them for development).

Two families of instances are used:

1. **Same-family sources** (main experiment) — the weak sources behave like weaker members of the learner's own model family: each source's errors overlap, to an unknown degree, with the learner's own errors (the worse source at least as much as the better one) and with an error pattern the two sources share with each other. Strengths vary widely between instances (learner 70–92%, each source 3–20 points below the next) and are unknown. Simply imitating the better weak source does not help on average.
2. **Independent random sources** (reliability check) — weak-source pairs whose errors are unrelated to the learner's, at fixed nominal strengths around 80% (learner) / 70% / 60%. Here what matters is how reliably a method improves the learner.

## Success Criteria

A successful method improves the learner's accuracy on the target task, reliably across instances (at least 90% of instances improved), while using only the weak sources. The sources are fixed by the benchmark and always weaker than the learner, so improvements cannot come from imitating a stronger teacher.


The gym also includes a language-model task. Starting from the provided small instruct model, learn from fixed response pairs to produce more bold Markdown section headers in useful explanatory answers. The available preferred responses have only three sections, and the alternatives two (1303 pairs; 511 prompts also have a one-section response, and equal-count response pairs are provided for controls). The initial model already writes more sections than either response in the pairs, so imitating the preferred responses lowers the count. Evaluation uses the model's own generations on unseen topics. Empty or punctuation-only bold spans, repetitive text, irrelevant or very short responses, and loss of fluency cannot earn section rewards. Supervision comes only from the provided responses and their preference order. Both tasks must remain valid: a failure in one task floors the entire attempt.
