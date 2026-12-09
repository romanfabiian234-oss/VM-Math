# V137–V139: checkpointed equal-budget tuning pilot
Same 12 trials, 115 updates/trial, seeded initialization, architecture space
and internal table-group split; shared four starting parameter configurations.
Baseline is a predetermined uniform random order (stdlib, no Optuna);
challenger is official Optuna 4.6.0 TPE, serial within each study. Two leased
jobs max. Wave 1 runs six trials; wave 2 continues the stores through trial 12;
stage admission from results is registered before wave 1. Freeze choices before
opening official TAT-QA TEST-gold: exclude normalized questions and canonical
tables shared with TRAIN or DEV, require 20 labels per class. Objective: class
balanced accuracy of the unit-scale head; not expression or answer accuracy.
Use TPE only if +1.5 pp on held and CPU <=1.3x random; otherwise default stays
simple and the result determines the next hypothesis. No FinQA TEST.
