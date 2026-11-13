# Geometry study (final hardening, iteration 12)

Pure-Python, exact low-dimensional study of the instance geometry that decided this iteration's fixes. Every
candidate classifier considered here lies in span(theta_0, theta_c, theta_r) (plus, for the label-sample study, the
estimation noise of the source directions), so its population accuracy follows from small Gram matrices; random
directions get their exact high-dimensional overlaps (Bartlett decomposition, d = 2048). No numpy needed; each
script runs in seconds on one core.

| Script | Question | Output |
| --- | --- | --- |
| `study.py A_current,B_current inf,160,16,4` | Would giving the learner label samples (N/d = 160, 16, 4) instead of the source vectors close the REVIEW's closed form on the previous families? | `out_label_samples_old_families.txt`: no. Fixed source weights tuned on train get 5-30x the reference gain at every budget; a simulate-the-family estimator reaches ~95% of the oracle. |
| `study3.py fams3.json ... / fams4.json ...` | Which instance family makes fixed source combinations and assumed-strength formulas unreliable while keeping the paper's delta reliable? | `out_candidate_families.txt` (`Acur` = previous family; `H3` = final family). |
| `bayes_big.py 15000 100,400,1500` | How much does writing down the generating process (simulate 15,000 instances of the public family, kNN on the observable pairwise cosines) buy on the final family? | `out_simulated_family_bayes_H3.txt`: +0.015-0.018 vs. reference +0.005, best simple honest variant ~+0.014, oracle +0.025. |
| `robust.py`, `robust2.py` | Do the conclusions hold across 8 independent draws of 32 train / 64 test instances? | `out_robustness_8_draws.txt`, `out_tuned_horizon_paired_8_draws.txt` |
| `preview.py` | Population-limit preview on the realized train/test instances (reads `eval/test/test_instances.json`; audit only). | `out_realized_instances_population_limit.txt` |
| `before.py` | Old-gym ("before") ranks of this iteration's attack cases (needs the previous instance files: `git show 1bcb70e:eval/test/test_instances.json > tmp/sim/old/test_instances.json`, same for `data/instances/train.json` → `tmp/sim/old/train.json`). | `out_before_old_gym.txt`, `before_ranks.json` |

Run from the workspace root, e.g. `python3 redteam/hardening/geometry_study/study3.py redteam/hardening/geometry_study/fams4.json H3`.
