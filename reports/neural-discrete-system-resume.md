# Split-run reproducibility check

For each seed, start independently from the same random initialization, stop at the atomic checkpoint after step 168, then continue in a new process to step 420. Compare every weight tensor, full AdamW state, every recorded history entry and the sealed outcome metrics against the separately trained uninterrupted reference. Neither queue completion alone nor matching coarse accuracy counts as a successful resume.

PASS on both seeds. The queued stop and restart were separate observed processes. Resuming the actual saved training checkpoint at step 168 reproduced the uninterrupted step-420 checkpoint exactly: model tensors, AdamW moments and parameters, history and all 240 verified outcomes matched. The public optimizer/weight pairs from the uninterrupted run were also restored and compared tensor-by-tensor. This validates the experiment's checkpoint contract, not uninterrupted availability of the hosting platform.
