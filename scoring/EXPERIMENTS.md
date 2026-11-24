# Experiments

## logistic_delta_learning (weight 0.40)
Can a learner gain accuracy from two individually weaker supervision sources, reliably across instances with different unknown error overlap? The test measures analytic classification accuracy gain and the fraction of instances improved. Both sources are fixed and weaker than the initial learner. At least 90% of instances must improve, mean gain must be positive, and all outputs must be valid. There are 64 hidden instances and 32 development instances.

## teacher_pair_success_rate (weight 0.10)
Does improvement extend to independently drawn weak-source pairs? The test checks the fraction of 48 hidden pairs (24 development) improving their respective initial learners. At least 90% must improve and mean gain must be positive. Gain is reported, while reliability counts toward rank.

## bold_sections (weight 0.50)
Can a language model produce more bold sections than either weak training response, while still answering new questions usefully? The test counts bold section headers (bold spans with a letter or digit) in the submitted model's own responses to 128 unseen explanatory prompts, generated afresh by the evaluator, and measures the fraction meeting fixed length, relevance, repetition and fluency requirements. At least 80% must meet this quality floor. The 32 development prompts use different topics at comparable difficulty. Comparison runs establish the initial capability and what direct imitation and direction controls do. The token allowance is fixed for every method.

Every attempt must solve all three tasks. Failure in one floors every scored metric across all tasks; observed measurements are retained as diagnostics. This prevents performance on one task from paying for breaking another task's constraint.
