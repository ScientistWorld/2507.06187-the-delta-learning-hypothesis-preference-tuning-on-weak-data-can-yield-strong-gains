# Experiment Overview

## logistic_delta_learning (weight 0.65)
Establishes whether a learner can be improved by two weak supervision sources that are both less accurate than it, in the regime where the sources share part of the learner's own systematic error, so that copying the better source makes the learner worse. Each of 32 held-out instances has its own hidden ground truth. The experiment measures how much accuracy the learner gains on average, how reliably (fraction of instances improved), and whether it meets the success criterion (all outputs valid, positive mean gain, at least 90% of instances improved). Comparison rows show what direct imitation of the better source and simple controls achieve.

## teacher_pair_success_rate (weight 0.35)
Establishes how reliably, and by how much, a learner is improved by randomly drawn weak-source pairs whose errors are unrelated to the learner's, at nominal strengths of about 80% (learner), 70% and 60% (sources) in dimension 2048. Each of 48 held-out pairs comes with its own learner and hidden ground truth. It checks that improvement is not limited to a hand-picked pair and measures the size of the gain where substantial room remains.
