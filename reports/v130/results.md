# VM-Math: frozen transfer to FinQA failed, scale diagnostic localizes one cause
From 1,147 official [FinQA](https://aclanthology.org/2021.emnlp-main.300/) TEST
questions, the strict replay and overlap filters retained **34 questions on
27 exact-distinct tables**. Data came from [FinQA revision 0f16e28](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742/dataset).
The frozen TAT-QA models solved **0/34** for both seeds and both architectures.
They retained all operands in **33/34** with learned retrieval. Joint models
predicted the direct numeric scale correctly **3/34 and 4/34**. Exact table and
numeric signatures and identical questions were excluded against TAT TRAIN;
issuer/filing independence could not be proven. This is a narrow external
test, not a claim about the whole corpus.

V132 forced the true multiplier 1 for the known direct-scale cohort. Joint
answers rose to **16/34 and 13/34**, independent models to **12/34 and 15/34**.
This is an oracle diagnostic, not a characteristic of deployment or proof
that the joint method transfers. Derived plans have further errors even
after scale is supplied. Next: train and compare scale heads on a fit-only
mixture of validated direct and percent formats; test on untouched source
groups, measuring the scale and whole computation separately. Do not tune
on these 34 items or report another score on them as independent confirmation.

From documented completion of V129 to start of V130: **739.72 s**, including
the inter-session wait with no prepared next job. Publishing the runnable
proposal to the queue took **0.107 s to start**. The data gate automatically
admitted V131 after **0.052 s**. V132 followed after **14.53 s** of diagnosis
and implementation; no scheduled wait was inserted. Exit status and actual
observed work are in [transfer log](transfer-queue.jsonl) and
[diagnostic log](diagnostic-queue.jsonl). No continued computation is
implied after the end of these runs.
