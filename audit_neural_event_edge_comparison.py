"""Check matched training contracts and summarize learned event-edge results."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from train_value_support_verifier import atom


METRICS = ("full_source_pairs", "exact_supported", "false_accepts", "exact_sources")
MATCHED = ("seed","steps","threads","lr","weight_decay","batch_size","aux_weight","data_sha256",
           "encoded_input_sha256","fit_order_sha256","parameters","initialization_sha256","code_sha256")


def read(path):
    return json.loads(path.read_text())


def slim(metrics):
    return {k: metrics[k] for k in METRICS}


def comparison(root, name):
    methods = ("linked", "detached")
    common_panel = None
    seeds = {}
    all_pass = True
    for seed in (37,83):
        fit = {arm: read(root/f"{name}-fit-{arm}-{seed}"/"result.json") for arm in methods}
        evaluate = {arm: read(root/f"{name}-held-{arm}-{seed}"/"result.json") for arm in methods}
        for key in MATCHED:
            if fit["linked"]["config"][key] != fit["detached"]["config"][key]:
                raise ValueError(f"unmatched fit for seed {seed}: {key}")
        for arm in methods:
            e = evaluate[arm]
            path = root/f"{name}-fit-{arm}-{seed}"/"weights.npz"
            w = sha256(path.read_bytes()).hexdigest()
            if w!=fit[arm]["weights_sha256"] or w!=e["weights"]["sha256"] or e["weights"]["metadata"]!=fit[arm]["config"]:
                raise ValueError("wrong learned result/checkpoint")
            panel = (e["inputs_sha256"],e["key_sha256"])
            if common_panel is None:
                common_panel = panel
            if (panel != common_panel or not e["preflight"]["gate"]["by_candidate_set"]["provided"]):
                raise ValueError("not the same independently covered panel")
        if evaluate["linked"]["rankings"]["lexical"] != evaluate["detached"]["rankings"]["lexical"]:
            raise ValueError("unstable fixed lexical predictions")
        rank = {arm: evaluate[arm]["rankings"]["trained"] for arm in methods}
        rank["lexical"] = evaluate["linked"]["rankings"]["lexical"]
        # Require the best criterion independently across the two controls.
        control = dict(full_source_pairs=max(rank[x]["full_source_pairs"] for x in ("lexical","detached")),
                       exact_supported=max(rank[x]["exact_supported"] for x in ("lexical","detached")),
                       false_accepts=min(rank[x]["false_accepts"] for x in ("lexical","detached")))
        linked = rank["linked"]
        outcomes = dict(gain=linked["full_source_pairs"]-control["full_source_pairs"],
                        supported_loss=control["exact_supported"]-linked["exact_supported"],
                        false_accept_increase=linked["false_accepts"]-control["false_accepts"])
        passed=(outcomes["gain"]>=3 and outcomes["supported_loss"]<=0 and outcomes["false_accept_increase"]<=0)
        all_pass &= passed
        parent_deltas = {}
        for p,left in linked["by_parent"].items():
            parent_deltas[p]={m:r["by_parent"][p]["full_source_pair"] for m,r in rank.items()}
        seeds[str(seed)]=dict(results={k:slim(v) for k,v in rank.items()},criteria=outcomes,
                              control=control,gate=passed,parent_results=parent_deltas,
                              train={arm:{"cpu_seconds":v.get("training_cpu_seconds",v["cpu_seconds"]),"wall_seconds":v["wall_seconds"],
                                  "peak_rss_mib":v["peak_rss_mib"],"steps":v["steps"],
                                  "last_training_batch":v["history"][-1]} for arm,v in fit.items()})
    return dict(gate=all_pass,results=seeds,inputs_sha256=common_panel[0],key_sha256=common_panel[1],
                caveat="Physical source-edge contrast pairs only, not general mathematical answer quality.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1,choices=(1,))
    a=p.parse_args()
    c=process_time()
    result=comparison(a.root,a.name)
    atom(a.out,dict(**result,cpu_seconds=process_time()-c))
    print(json.dumps({"gate":result["gate"],"seeds":{
        k:v["results"] for k,v in result["results"].items()}}))
