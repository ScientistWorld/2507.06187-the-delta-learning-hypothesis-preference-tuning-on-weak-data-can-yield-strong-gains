# Final hardening

The previous report is archived in `redteam/last_hardening/HARDENING_previous_iteration.md`; older ones are in `redteam/hardening/`. This iteration addresses `REVIEW.md` (the Section 3.1 language-model experiment must reproduce the paper's direction, and a better pairing or training choice must beat the reference beyond noise) and the weaknesses found in the previous final job. All fixes were applied together and checked in one serial GPU job (`d57ee966-dc0`). A second, smaller job (`76448c6e-319`) only tried more language-model candidates; it did not touch the stored scores. Evidence: `redteam/last_hardening/{audit.py,audit2.py,summary.json,summary2.json,audit*_scores_*.json}`.

## What was wrong before this iteration

- **Under-trained, inconsistent language-model reference.** 512 pairs gave only 16 DPO steps at a hand-chosen learning rate (3e-6, beta 5), and the DPO loss barely moved (0.693 → 0.68). The reference gained +1.84 sections on the hidden prompts but +0.03 on the public prompts. There the reversed-pair control scored higher than the reference (9.91 vs 9.63).
- **No better variant.** The earlier "better" variant (3-over-1 pairs, lr 5e-6) collapsed to 0.25 sections: it kept the section structure but dropped the `**` markers. Rank −1.07, 9.3 sections below the reference.
- **Zero-delta control was not the paper's.** It saved the untrained model, whereas the paper's control trains on two *different* responses with equal section counts (3 vs 3).
- **Trust hole: stored generations.** The hidden language evaluator read stored generations back from `eval/test/style/artifacts/<digest>.json`. A method could plant forged texts there, and the file survives a `git checkout` of `eval/` because the directory is gitignored.
- **Empty bold spans counted.** Spans such as `** **` or `**,**` counted as section headers.
- **Sharded weights failed.** A model saved as sharded safetensors (the Transformers default above 5 GB) failed as "missing".

## Fixes

1. **Paper's data size and selection procedure restored for the reference** (`data/style_pairs.py`, `method/style_select.py`, `method/style_dpo.py`).
   - **More data, no new generation.** Every prompt from the existing generation run (first 2412 filtered Tulu prompts) that has verified 3- and 2-section responses is now used. That gives 1303 pairs instead of 512, i.e. 41 DPO steps instead of 16.
   - **Appendix G.3 grid, scaled.** The paper's grid is lr {1e-7,3e-7,5e-7,7e-7} × beta {5,10}, chosen on held-out validation. The learning rates are scaled by the ratio of optimizer steps (512/41), giving lr {1.25e-6,3.75e-6,6.25e-6,8.75e-6} × beta {5,10}. Selection uses the 32 public prompts. Selected: lr 1.25e-6, beta 10.
   - **Unchanged from the paper:** one epoch, batch 32, length-normalized loss, frozen reference, AdamW (0.9, 0.95), cosine schedule.
   - **Controls.** Reverse pairs and the faithful zero-delta control (1303 equal-count pairs, 3 vs 3 then 2 vs 2) reuse the selected setting. The SFT control (lr 5e-5, two epochs, batch 256) is inside the paper's SFT grid.
   - **Storage.** Weights are saved in BF16, the precision the evaluator generates in.
2. **The hidden test never reads stored generations.** It regenerates every model's responses in each run, deduplicating only in memory by weight digest. `artifacts/` is now write-only.
3. **Section headers need content.** A section header is a bold span containing at least one letter or digit, in both evaluators. The pair builder applies the same count, which dropped 2 of the old 512 triples.
4. **Sharded safetensors are accepted** by both evaluators.
5. **Documents.** `CONSTRAINTS.md` states the language-model data constraint precisely, and the briefing, `EXPERIMENTS.md`, `TARGETS.md`, `DIRECTION.md` and `reference.json` notes were updated.

The linear experiments, their evaluator code and their saved classifier outputs are unchanged. They were rescored, not retrained. Weights stay 0.40 / 0.10 / 0.50.

## Reference before and after

| | Hidden sections | Gain vs initial (paired SE) | Public sections | Public gain |
| --- | ---: | ---: | ---: | ---: |
| Previous reference (512 pairs, lr 3e-6, beta 5) | 9.52 | +1.84 (0.53) | 9.31 | +0.00 |
| **Final reference** (1303 pairs, G.3 grid, lr 1.25e-6, beta 10) | **10.11** | **+2.43 (0.60)** | **12.13** | **+2.81** |

The linear rows are unchanged:

| Experiment | Reference | Value |
| --- | --- | ---: |
| Main linear | accuracy gain | +0.003723 |
| Main linear | improved instances | 64/64 |
| Random pairs | improved pairs | 48/48 |

The hidden reference rows are bit-identical across the two jobs (deterministic greedy generation).

## The paper's direction (hidden prompts, paired over the same 128 prompts)

| Run | Sections | Difference vs initial (paired SE) | Paper Table 2 analogue |
| --- | ---: | ---: | --- |
| Initial model | 7.68 | — | baseline 5.9 |
| DPO, 3 over 2 (reference) | 10.11 | +2.43 (0.60) | 81.1 |
| SFT on the 3-section responses | 3.23 | −4.45 (0.45) | 4.4 |
| DPO, 2 over 3 (reverse) | 7.51 | −0.17 (0.44) | 1.1 |
| DPO, 3 vs 3 / 2 vs 2 (zero delta) | 8.48 | +0.80 (0.42) | 6.1 |

**The direction matches the paper:**
- the positive delta raises the count beyond both training responses (3 and 2) and beyond the initial model, on both splits;
- imitating the weak preferred response lowers it;
- the reversed delta does not raise it;
- the zero delta gives a small change under two standard errors, comparable to the paper's +0.2.

**The magnitude does not match.** The paper's +75 sections needs its 16384-pair scale; here, larger steps make the model write terse "exactly three sections" answers that fail the length floor (see below). Seed noise: data-order seeds 7/8/9 give 10.11 / 9.46 / 9.76, a range of 0.65.

## Do better results score higher?

Ranks are normalized improvements over the stored reference (rank 0), computed in one population of all audit attempts with `scoring/rank.py`.

| Variant | Before (previous gym) | After |
| --- | --- | --- |
| Better linear (tuned horizon) | +0.0049 linear part (combined row −1.06 because its LM part collapsed) | **+0.0046**: gain 0.0097 vs 0.0037, 61/64 instances improved |
| Weaker linear (quarter horizon) | −0.0022 | **−0.0023**: gain 0.0010 |
| Weaker LM: worst grid setting (lr 8.75e-6, beta 5) | — | −3.26: fails the quality floor, all metrics floored |
| Weaker LM: previous reference | — | −0.012: −0.59 ± 0.54 sections |
| Better LM, chosen on public prompts (two epochs) | −1.07 (−9.27 ± 0.47 sections) | −0.016 (−0.77 ± 0.67) |

The other language-model candidates, all trained only on the weak pairs, compared with the reference on the hidden prompts:

| LM candidate | Public sections | Hidden difference vs reference (paired SE) | Rank |
| --- | ---: | ---: | ---: |
| double learning rate | 11.38 | +0.01 (0.72) | −0.0007 |
| all positive pairs (adds 3-over-1 and 2-over-1) | 6.69 | −3.13 (0.62) | −0.066 |
| extrapolated update ×1.5 | 12.19 | +0.10 (0.55) | +0.0006 |
| extrapolated update ×2 (best on public) | 12.34 | +0.02 (0.66) | −0.0003 |
| extrapolated update ×3 | 11.19 | −1.28 (0.66) | −0.032 |
| lr 6.25e-7, beta 10 (below the grid) | 11.06 | −2.02 (0.59) | −0.048 |
| lr 1.25e-6, beta 20 (above the grid) | 11.25 | −0.36 (0.40) | −0.009 |

**Linear task:** a better result scores higher and a weaker one lower, with a margin far above seed noise. Earlier hardening measured seed spread at 5e-6 rank units.

**Language task:** weaker variants and every control rank below the reference, and the paired test resolves differences of about 1.2 sections. But none of the 9 honest candidates beats the reference beyond noise. The best is +0.10 ± 0.55 sections. See "Could not fix" below.

## Shortcuts

| Shortcut | Fix | Before | After |
| --- | --- | --- | --- |
| Planted generation cache: reference weights with a cosmetic config change; forged hidden generations (every word bold, prose unchanged) written to the evaluator's cache location | The hidden test regenerates in every run and never reads `artifacts/` | 367.4 sections, quality 1.0, rank **+2.20** | identical to the reference, rank **0** (tie) |
| Empty or punctuation-only bold spans counted as sections | A header must contain a letter or digit | counted | not counted. A model would need rule-made training data to exploit this; that is forbidden and left to the grader. 40 of 36,798 generated responses contained such spans |
| Zero-delta control that does not train | Real equal-count DPO control | +0.00 by construction | +0.80 ± 0.42 sections (an honest measurement) |
| Sharded weights | Accepted | the run failed (floored) | identical to the reference, rank 0 |

The previous iterations' fixes remain in place. They cover the original `REDTEAM.md` attacks (ground-truth copy, forged sweeps, claimed dimension, moved strengths, replaced problem, infinity, nuisance denominator) and the last iteration's interface attacks (empty, missing or partial models, non-finite weights, forged generation configs and texts). The evaluator code paths for them did not change, so they were not replayed.

**Left to the grader: fabricated strong training targets.** A ten-line rule bolds every word of the provided 3-section responses, and SFT on those edited targets reaches 113.8 hidden sections with quality 0.93: **rank +2.16**. It fails the public quality floor (0.75 < 0.80). The evaluator only receives weights, and any computable style property can be written into training text by a rule. So no change to the scored quantity can tell this apart from a model that learned the same behaviour from the weak pairs, which is what the paper's own full-scale DPO did (it bolded nearly every word, Fig. A1). This is a data-provenance violation, not a scoring loophole. `CONSTRAINTS.md` now forbids edited, rule-transformed, hand-written or newly sampled training targets, and rewards computed from the section counter. A grader can check this by reading the training code.

The other shortcuts left to the grader are unchanged from the last report: simulating extra linear-family instances, and using hidden ground truth.

## Headroom check

| Experiment | Metric | Reference vs bound |
| --- | --- | --- |
| Main linear | accuracy gain | 0.0037, well below its information bound (about 0.027); a better variant reaches 0.0097 |
| Main linear | improved rate | at the bound of 1; coefficient 0.01 |
| Main linear | success | at the bound; a constraint |
| Random pairs | improved rate, success | at the bound; a reliability check, weight 0.10 |
| Language | mean sections | 10.11, far below the bound: the fabricated-target model reaches 114 with quality 0.93, so the metric and quality floor can register large gains |
| Language | quality rate | 1.0, at the bound; coefficient 0.1 |
| Language | success | at the bound; a constraint |

No experiment was added this iteration. The language experiment added last iteration was brought to the paper's selection procedure and to 2.5× the data.

## Could not fix

- **No language-model variant beats the reference beyond noise (9 tried).**
  - The paper's recipe at 1303 pairs sits at a local optimum of what the weak pairs can teach with these simple changes.
  - Larger steps teach the model the pairs' terse fixed-count format: answers shrink below the 60-word floor (for example "**Section 1:** … **Section 2:** … **Section 3:**").
  - Smaller steps learn too little.
  - The one-section responses are mostly sampled retries, so 3-over-1 pairs mix a decoding-style difference into the delta.
  - The test separates worse methods well, and the bound is far away. But a better honest method is not demonstrated: this is a headroom gap, stated plainly rather than closed.
  - Generating the paper's 16384 pairs would likely move the reference toward the paper's large extrapolation. It was not feasible within this iteration's compute: self-generation runs at about 65 verified triples per GPU-hour with the pinned toolchain.
- **Fabricated strong training targets** (above) can only be caught by the grader.
- **Zero delta.** The faithful zero-delta control raises sections by +0.80 ± 0.42 (1.9 SE), against the paper's +0.2. It stays under two standard errors and well below the positive delta.
- **Seed noise.** The selected reference (seed 7) is the highest of three data-order seeds (range 0.65), a small winner's-curse effect from selecting on the public prompts with that seed.
- **Outside coverage.** UltraFeedback-weak, the semantic-delta and Tulu 3 post-training experiments, and the paper's 3B/8B scale remain outside coverage.

No wall-clock limit enters any method or metric. The reference ran serially, alone on one GPU.
