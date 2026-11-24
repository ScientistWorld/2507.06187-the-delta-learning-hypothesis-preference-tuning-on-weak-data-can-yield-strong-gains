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

The paper's bold-section language-model control is reproduced at reduced scale below. Its UltraFeedback-weak, semantic delta, and Tulu 3 post-training experiments remain outside coverage. In the paper's random-teacher geometry (errors independent of the student's), imitation of a weak teacher also improves the student in high dimension, so the benchmark's main experiment uses "same-family" teachers: each teacher's error overlaps with the student's own error to an unknown degree (the weaker teacher at least as much, which keeps Condition C1 true) and with an error the two teachers share, at broadly varying strengths. In this regime imitation of the chosen teacher does not help on average while the delta does. The random-teacher geometry is kept as the second experiment, which checks the reliability claim of Corollary 6.2 / Remark 6.2.

The delta-learning update and its Theorem 6.1 training length are unchanged from the paper. Only the instance families were changed in the final hardening; see `HARDENING.md`.


## Controlled language-model experiment (Section 3.1)

`data/style_pairs.py` follows Appendix G.3: take Tulu 3 user prompts, append an exact section-count instruction, generate responses with the initial instruct model, regex-filter exact 1/2/3-section responses, and train using the general bold-section instruction. Every prompt among the first 2412 filtered prompts with verified 3- and 2-section responses gives one pair (1303 pairs; 511 also have a verified 1-section response). `method/style_dpo.py` performs full-parameter, length-normalized DPO with a frozen initial model, AdamW (0.9, 0.95), cosine schedule, 3% warmup, batch 32, one epoch. Response tokens including EOS alone contribute to the loss. `method/style_select.py` runs the Appendix G.3 learning-rate x beta grid and keeps the setting with the most quality-qualified sections on the 32 public validation prompts. Controls reverse the pairs, or use two different verified responses with equal section counts (zero delta, the paper's 3 vs 3); SFT directly maximizes the preferred response likelihood. Evaluation uses greedy decoding and the same chat template as training. Data generation first tries greedy decoding, then retries failed exact-count responses with up to seven fixed-seed samples (temperature 0.8, top-p 0.95), retaining only regex-verified original model responses.

Scale: Qwen2.5-1.5B-Instruct and 1303 verified pairs (41 DPO steps) replace the paper's gated Llama-3.2-3B-Instruct and 16,384 examples (512 steps). The paper's DPO grid lr {1e-7, 3e-7, 5e-7, 7e-7} x beta {5, 10} is scaled by the ratio of optimizer steps to lr {1.25e-6, 3.75e-6, 6.25e-6, 8.75e-6} x beta {5, 10}; validation selects lr 1.25e-6, beta 10 (larger steps make the model write short fixed-count answers that fail the length floor). Reverse and zero-delta controls reuse the selected setting. SFT uses batch 256, two epochs and rate 5e-5 (within the paper's sweep). Weights are trained in FP32 with BF16 forwards and saved in BF16, the precision the evaluator generates in. The original Table 2 remains in scoring/reference.json under _paper_reported_table_2.
