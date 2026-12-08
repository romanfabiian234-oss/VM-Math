"""Check matched goal-synthesis evidence by parent pair and budget."""
import argparse
import json
from pathlib import Path
from time import process_time

P="reg-goal-v1"


def read(path):
    return json.loads(path.read_bytes())


def run(a):
    cpu=process_time(); results={};pass_all=True
    for seed in (37,83):
        d={}
        fits={arm:read(a.root/f"{a.fit_prefix or a.prefix}-fit-{arm}-{seed}"/"result.json") for arm in ("full","permuted")}
        one=fits["full"]["config"];two=fits["permuted"]["config"]
        for k in ("seed","steps","threads","initial_sha256","order_sha256","data_sha256",
                  "teacher_sha256","parameters","code_sha256","generator_sha256"):
            if k in one or k in two:
                if one.get(k)!=two.get(k):raise ValueError("unmatched goal protocol: "+k)
        if one.get("input_sha256")==two.get("input_sha256"):
            raise ValueError("control accidentally received identical goals")
        for width,budget in ((3,96),(8,192)):
            data={}
            for arm in ("full","permuted","beam"):
                g=read(a.root/f"{a.prefix}-held-{arm}{width}-{seed}"/"result.json")
                if (g["beam"],g["budget"])!=(width,budget) or not g["gate"] or (arm!="beam" and
                     g["weights_sha256"]!=fits[arm]["weights_sha256"]):
                    raise ValueError("wrong goal score artifact")
                data[arm]=g
            if len({g["fixture_sha256"] for g in data.values()})!=1:
                raise ValueError("different goal evaluation rows")
            cur=data["full"]; p={}
            for arm,d0 in data.items():
                t=d0["results"]["total"]
                if t["positive"]!=a.expected_positive or t["rows"]!=a.expected_rows or len(d0["parents"])!=a.expected_pairs:raise ValueError("sealed goal case counts changed")
                p[arm]=dict(rows=t["rows"],exact=t["exact_positive"],pairs=d0["complete_pairs"],expansions=t["expansions"],
                    score_calls=t["scores"],refused=t["refused"],s=t["wall_seconds"],false_accept=t["false_accept"])
            deltas={}
            for arm in ("beam","permuted"):
                base=data[arm]
                deltas[arm]=dict(wins=sum(bool(v["complete"]) and not base["parents"][k]["complete"] for k,v in cur["parents"].items()),
                                 losses=sum(not v["complete"] and bool(base["parents"][k]["complete"]) for k,v in cur["parents"].items()),
                                 net=p["full"]["pairs"]-p[arm]["pairs"])
            ok=deltas["permuted"]["net"]>=4 and deltas["beam"]["net"]>0 and not p["full"]["false_accept"]
            pass_all &= ok
            d[str(width)]=dict(arms=p,paired_comparison=deltas,gate=ok)
        results[str(seed)]=d
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp")
    z=dict(gate=pass_all,results=results,cpu_seconds=process_time()-cpu)
    p.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");p.replace(a.out)
    print(json.dumps(z))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--prefix",default=P)
    p.add_argument("--fit-prefix")
    p.add_argument("--expected-positive",type=int,default=48)
    p.add_argument("--expected-rows",type=int,default=52)
    p.add_argument("--expected-pairs",type=int,default=24)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
