# A provable theorem can still be the wrong translation (V358)

Reconciled the [ProofNet-Verified author audit](https://github.com/marcusm117/ProofNet-Verified/tree/57c4e00534b242138713909050dcaf2162e34c4b/error_taxonomy) at the two verified summary blobs. Matched case IDs and checked every summary count against its per-item metadata. No theorem payload, archived proof, solver or training was used.

Both versions cover the **same 367 problem roots**. Of these, 101 were flagged in both, 104 only in the original, 2 only in ProofNet#, and 160 in neither. At least 53 unique IDs have an explicit or implicit missing-premise label in one version; 19 in both. The two releases must not be split as independent mathematics.

Under the authors' labels, **90 of 195** structurally unfaithful original formalizations and **32 of 94** structurally unfaithful ProofNet# formalizations were nevertheless labeled provable. Provability alone would therefore miss many real translation mismatches in this audit. Ambiguous or incorrect natural-language sources were counted separately. These are author judgments reproduced from metadata, not proofs reverified by VM-Math.

This is a candidate diagnostic source, not a new training set. Use any exact counterexample witnesses only after independently checking the original and corrected domains, keep all versions of the same problem together, and keep official benchmark material out of training. Look for an independently authored non-benchmark stratum before proposing a learned evaluation.
