# Paper's Method

## Key Contribution

The delta learning hypothesis: paired weak examples carry an improvement direction through their relative quality gap, even when neither example is strong enough to improve the learner by direct imitation (supervised fine-tuning on the weak chosen data hurts or at best does not help).

## Approach (as reproduced)

The paper's language-model experiments preference-tune with DPO on chosen-weak / rejected-weaker responses. This gym reproduces the paper's Section 6 logistic-regression analysis of the same computation:

- Student `theta_0`, chosen teacher `theta_c`, rejected teacher `theta_r` are linear classifiers; teachers assign pseudo-labels `y_t = 1{<theta_t, x> >= 0}` to fresh Gaussian inputs.
- The student minimizes the naive preference loss `L = -(log p(y_c|x) - log p(y_r|x))` (an unnormalized SimPO) with mini-batch SGD (Eq. 6–7). Its gradient is `-(y_c - y_r) x`, so in expectation every step moves along `v_delta = theta_c/|theta_c| - theta_r/|theta_r|` (Prop. F.1, Eq. 13–14).
- Training length follows Theorem 6.1: `eta * T = kappa |theta_0| / (4 |v_delta|^2)` with `kappa` the Condition C1 margin. `kappa` needs the ground truth, so the reference estimates the horizon as the mean theorem horizon over each experiment's train instances and applies it to all instances; SGD uses `T = 160` steps of batch `B = 2048 = d` (the theorem's `B = Theta(d)`).
- `delta_learning_population_reference` is the exact population ray at the same horizon.
- Controls (paper Sections 3.1–3.2): reversed preference, zero delta (identical teachers), random preference; baseline: logistic SFT on the chosen teacher's labels with the same optimizer budget; converged SFT is the chosen teacher itself.

Code: `method/logistic_delta_train.py` (method and controls), `baseline/logistic_sft.py`.

## Main Claims

- Theorem 6.1 / Remark 6.1: under Condition C1, delta learning improves a student that is stronger than both teachers; the gain is Θ(κ²), growing with the teacher gap.
- Corollary 6.2 / Remark 6.2: for an 80% student and random 70%/60% teacher pairs in d > 2000, at least 90% of pairs improve the student.
- Hypothesis condition 1: SFT on the weak chosen data does not help; reversed/zero deltas do not help.

## Reproduction notes

The paper's LLM experiments (UltraFeedback-weak, bold-section control, semantic delta, Tulu 3 post-training) are not reproduced. In the paper's random-teacher geometry (errors independent of the student's), imitation of a weak teacher also improves the student in high dimension, so the benchmark's main experiment uses "same-family" teachers: each teacher's error overlaps with the student's own error to an unknown degree (the weaker teacher at least as much, which keeps Condition C1 true) and with an error the two teachers share, at broadly varying strengths. In this regime imitation of the chosen teacher does not help on average while the delta does. The random-teacher geometry is kept as the second experiment, which checks the reliability claim of Corollary 6.2 / Remark 6.2.

The delta-learning update and its Theorem 6.1 training length are unchanged from the paper. Only the instance families were changed in the final hardening; see `HARDENING.md`.
