# Mean and total from explicit measurements

This is an experimental, opt-in typed evaluator and a controlled text experiment. It is not a new serving default or a general word-problem solver.

## The issue
At the point (6,9,12) the mean is 9, as is (6+12)−9. Change the last input to 15: the two legal answers are now 10 and 12. Even a unique numeric fit inside the earlier two-step grammar need not capture the problem's actual meaning.

A factual sentence may state a quantity outright (parent=self, sign=+1), or a signed offset from another quantity. We require three observations and no cycles. For example:

    from d12xar_forest_guard import coefficients, evaluate
    f = ((0,1), (0,1), (1,-1))       # a, a+b, a+b−c
    assert coefficients(f) == (3,2,-1)
    assert evaluate(f, (12,6,3), 3, profile="positive") == 15
    assert evaluate(f, (12,6,4), 3) is None   # exact integer mean required

Use the checked entry point. Invalid structure, scalar type or profile raises ValueError. Counts require both observations and restored quantities nonnegative, positive strictly positive, signed allows negatives. None denotes a valid but nonintegral result. The low-level kernel assumes valid input; for example its weights and restore routines disagree on ((0,-1),(1,1),(2,1)). The checked entry rejects this explicitly. This was verified against an independently written recursive oracle (162,000 finite grid calls, 47 malformed cases and 30 profile boundaries). No NLP accuracy follows.

Each signed observation contributes once per descendant including itself. The 49 acyclic signed trees yield 46 coefficient triples; pairing sum and exact mean gives 92 distinct maps. Only total of three absolute values overlaps the old 80 functions. All 7,359 unequal old-vs-new pairs have a finite common-legal signed separator. That proves inequality, not equality by sampling. The single identity follows from expansion.

## Reproduce
Run from the same directory as the earlier finite-rank-code-r2 package (commit 5f1387392a4f0eca4be9bcc41046211d80dcfd92). The old-dictionary check in d12xar_forest.py uses the three existing d12xar_symbol, d12xar_orbit_distance, d12xar_orbit_code modules and their d12xar_math dependencies. The typed guard itself uses only the Python standard library and d12xar_forest. CPU PyTorch 2.8.0 and NumPy are required for learned and numerical stages. Use ordinary Python with assertions enabled; use a fresh output directory. No online access, author corpus, or saved weights are needed for these synthetic stages.

    d=$(mktemp -d)
    for name in forest forest_guard forest_data forest_parse forest_learn forest_blind forest_numeric; do
      file=$(printf '%s' "$name" | tr _ -)
      python -B "d12xar_$name.py" --threads 1 --out "$d/d12xar-$file.json" || exit 1
    done

The training stage writes local NPZ state files into that directory. The numeric audit reopens them with pickle disabled and checks original decisions before changing anything. Different software versions can change fitted model weights. Compare scores, not private archive names. Run the independent checks with `python -B -m unittest -v test_forest_guard_independent.py`.

## What the experiment establishes

* 1,200 training prompts use dependency depth at most one. Each test quartet contains both a fork and a chain and asks both the total and the mean. A one-name substitution switches the link while keeping numbers fixed. All 48 chain functions are absent from training. The three styles each have 96 such groups. They share a generator; they are not independent human tests. The frontend relies on three one-number sentences, three capitalized actors and a separate nonnumeric goal. The chart enumerates actor orientations and signs, disallows cycles and pools by exact coefficient class. Only lexical role and question scores are learned.
* Every full model and the structured retrieval control solved all familiar-style groups. On the first wording shift the joint objective solved 81/91/80 complete quartets (seeds 911/2393/4001); retrieval solved 96. On the harder shift, joint solved 11/17/11 vs retrieval 31. No promotion. The word-token bag collision counts **80/71/67**, not the original whitespace counter's zeros, are the meaningful comparison. On the harder shift 492/768 one-sign substitutions produce identical features; this does not explain every error.
* Numeric stress is post hoc. For each group enumerate distinct ordered triples from 3,6,…,18 that keep all restored counts positive under both readings. All new means are integral. Count full quartets, not independent samples; “stable” requires correctness on **every** alternative in the group. A spurious rule requiring the largest input to be an absolute quantity improved the hardest-style retrieval result from 31 to 39 original quartets but failed all 2,880 nonlargest-root alternatives. Positive-state feasibility improved 1,350 to 1,932 of 6,096 counterfactual quartets, but left all-alternative success at 31/96. These findings do not establish a general semantic benefit.
* The separate natural evidence in the aggregate is descriptive only: a previously reviewed 42-question TRAIN subset with an average/mean cue, not an untouched benchmark. The controlled parser accepted zero. Two reviewers agreed on seven direct means and four signed formulas for a subset identified by the second reviewer before independent formula derivation. Before scoring a separate soft classifier, 132 potential false negatives were replaced in synthetic training. The learned factorized classifier failed its gate; the direct lexical rule was stronger. Private annotations are not bundled and this natural follow-up is not part of the public synthetic replay.
