"""Predetermined factorial and paired unit-plan comparison."""
import argparse
import json
from pathlib import Path
from random import Random
from time import process_time

P="unit-ord-v1"
KEYS=("seed","threads","steps","parameters","initialization_sha256","code_sha256")
DATA_KEYS=("data_sha256","encoded_input_sha256","fit_order_sha256")


def load(path):
    return json.loads(path.read_text())


def compare_pair(left,right):
    if left["fixture_sha256"]!=right["fixture_sha256"]:
        raise ValueError("unit scoring differed in public rows")
    deltas=[]
    for key,a in left["parents"].items():
        b=right["parents"][key]
        if a["supported_pair"]!=b["supported_pair"]:
            raise ValueError("pair membership differs")
        if a["supported_pair"]:
            deltas.append(int(a["pair"])-int(b["pair"]))
    if not deltas:
        return dict(n=0,wins=0,losses=0,gain=0,interval=None)
    rng=Random(94021)
    n=len(deltas)
    boot=sorted(sum(rng.choices(deltas,k=n)) for _ in range(1500))
    return dict(n=n,wins=deltas.count(1),losses=deltas.count(-1),gain=sum(deltas),
                interval=[boot[37],boot[1462]])


def metrics(a):
    b=a["results"]["total"]
    return {k:b[k] for k in ("positive","coverage","full_supported","full_supported_pairs","false_accept",
                            "unsafe_attempt","top1_supported","answer_only_wrong_plan")}


def run(a):
    c=process_time()
    by_split={}; source_days={}
    datasets=("original","variation") if not a.mixture else ("original","variation","mixture")
    for seed in (37,83):
        suffix=str(seed)
        fit={}
        for d in datasets:
            fit[d]={m:load(a.root/f"{P}-fit-{d}-{m}-{seed}"/"result.json") for m in ("aligned","permuted")}
            x,y=(fit[d][m]["config"] for m in ("aligned","permuted"))
            for k in (*KEYS,*DATA_KEYS):
                if (k in x or k in y) and x.get(k)!=y.get(k):
                    raise ValueError(f"matched config differs: {k}")
        source_days[suffix]={f"{d}_{m}":dict(cpu=fit[d][m]["cpu_seconds"],wall=fit[d][m]["wall_seconds"],
                                            rss=fit[d][m]["peak_rss_mib"],weights=fit[d][m]["weights_sha256"])
                             for d in datasets for m in ("aligned","permuted")}
        for split in a.splits.split(","):
            lexical_seed=37 if split in ("fresh","mixedfresh") else seed
            observed={"lexical":load(a.root/f"{P}-{split}-lexical-{lexical_seed}"/"result.json")}
            for d in datasets:
                for m in ("aligned","permuted"):
                    q=load(a.root/f"{P}-{split}-{d}-{m}-{seed}"/"result.json")
                    if (q["weights_sha256"]!=fit[d][m]["weights_sha256"] or not q["gate"]):
                        raise ValueError("unverified weights/panel")
                    observed[f"{d}_{m}"]=q
            base=observed["variation_aligned"]
            candidate=observed[("mixture" if a.mixture else "variation")+"_aligned"]
            controls=[x for x in observed if observed[x] is not candidate]
            cs={x:compare_pair(candidate,observed[x]) for x in controls}
            target=metrics(candidate)
            mode_check=dict(gain_vs_each=min((z["gain"] for z in cs.values()),default=0),
                            false_accept=target["false_accept"])
            by_split.setdefault(split,{})[suffix]=dict(paired=cs,totals={k:metrics(q) for k,q in observed.items()},
                direction_effect=compare_pair(base,observed["variation_permuted"]),
                data_effect=compare_pair(base,observed["original_aligned"]),mode_check=mode_check)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp")
    d=dict(results=by_split,train=source_days,cpu_seconds=process_time()-c,
           interpretation="Small paired screen; interval resamples whole supported parent pairs.")
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n");p.replace(a.out)
    print(json.dumps({s:{k:v["mode_check"] for k,v in z.items()} for s,z in by_split.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--splits",required=True)
    p.add_argument("--mixture",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
