"""Transfer frozen V202 scratch role encoders without adapting to the V203 cohort."""
import argparse
from pathlib import Path
from experiment_queue import atomic
from eval_cogcomp_syntax_transfer_v200 import evaluate
from screen_svamp_role_transfer_v203 import inspect_transfer

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","asdiv","gsm-train","root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,required=True,choices=(1,))
    a=p.parse_args()
    receipt,rows=inspect_transfer(a.source,a.asdiv,a.gsm_train,include_rows=True)
    assert receipt["admitted"] and receipt["seal"]=="7f447c617372715e9d9fd837735e9d7e6894965b7b58187574074fd1bec06f59"
    observed=evaluate(rows,a.root,"v202-natural-role")
    gate={}
    for seed in (37,83):
        n,c=(observed[f"{arm}-{seed}"] for arm in ("native","scrubbed"))
        diff=n["balanced_accuracy"]-c["balanced_accuracy"]
        reverse=n["correct_by_direction"][1]/receipt["directions"][1]
        gate[seed]=dict(native_minus_control=diff,reverse_accuracy=reverse,
                        passed=n["balanced_accuracy"]>=.65 and diff>=.05 and reverse>=.55)
    atomic(a.out,dict(scope=receipt["seal"],directions=receipt["directions"],observed=observed,seed_gate=gate,
                      supported=all(x["passed"] for x in gate.values()),first_position_balanced_accuracy=.5))
