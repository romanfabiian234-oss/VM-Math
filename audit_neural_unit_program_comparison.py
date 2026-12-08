"""Compare paired unit plans with two controls without choosing a held threshold."""
import argparse
import json
from pathlib import Path
from time import process_time


MATCH_KEYS=("seed","steps","threads","parents","data_sha256","encoded_input_sha256",
            "fit_order_sha256","initialization_sha256","parameters","code_sha256")


def read(p):
    return json.loads(p.read_bytes())


def summary(r):
    return {k:r[k] for k in ("full_supported","full_supported_pairs","full_pairs","false_accept",
                             "unsafe_attempt","answer_only_wrong_plan","top1_supported","correct_target_unit")}


def run(a):
    c=process_time()
    panels={};all_pass=True
    for seed in (37,83):
        forms={}
        for mode in ("linked","detached","lexical"):
            scope=seed if mode!="lexical" or a.split=="dev" else 37
            pref=a.lexical_prefix if mode=="lexical" and a.lexical_prefix else a.prefix
            p=a.root/f"{pref}-{a.split}-{mode}-{scope}"/"result.json"
            forms[mode]=read(p)
        common={k:forms["linked"][k] for k in ("inputs_sha","key_sha","independent")}
        for arm in forms.values():
            if not arm["gate"] or any(arm[k]!=v for k,v in common.items()):
                raise ValueError("mismatched public evaluation panel")
        for k in MATCH_KEYS:
            x,y=forms["linked"]["config"],forms["detached"]["config"]
            if k in x or k in y:
                if k not in x or k not in y or x[k]!=y[k]:
                    raise ValueError(f"matched unit jobs differ in {k}")
        links=forms["linked"]
        controls=("detached","lexical")
        S="full_supported_pairs"
        total={m:r["results"]["total"] for m,r in forms.items()}
        improvements={m:total["linked"][S]-total[m][S] for m in controls}
        false=total["linked"]["false_accept"]
        neg=[total[m]["false_accept"] for m in controls]
        pos=[total[m]["full_supported"] for m in controls]
        strata={}
        paired={}
        for mode in controls:
            before=forms[mode]
            strata[mode]={f:links["results"][f][S]-before["results"][f][S]
                          for f in links["results"] if f!="total"}
            paired[mode]={"winner":sum(r["supported_pair"] and r["pair"] and not before["parents"][k]["pair"]
                                       for k,r in links["parents"].items()),
                          "loser":sum(r["supported_pair"] and not r["pair"] and before["parents"][k]["pair"]
                                      for k,r in links["parents"].items())}
        aliases={m:total["linked"]["answer_only_wrong_plan"]-total[m]["answer_only_wrong_plan"]
                 for m in controls}
        if a.split=="held":
            passed=(min(improvements.values())>=4 and false==0 and
                    all(n>=-1 for changes in strata.values() for n in changes.values()) and
                    all(any(strata[m].get(f,0)>0 for f in ("compatible_decoys","reciprocal_rate"))
                        for m in controls))
        else:
            # Development is diagnostic: at least two full supported pairs
            # against both controls and no trading more false accepts for them.
            passed=min(improvements.values())>=2 and false<=min(neg) and total["linked"]["full_supported"]>=max(pos)
        all_pass &= passed
        panels[str(seed)]=dict(totals={m:summary(r) for m,r in total.items()},strata=strata,paired=paired,
                        alias_error_change=aliases,improvements=improvements,gate=passed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    z=dict(results=panels,gate=all_pass,split=a.split,cpu_seconds=process_time()-c)
    tmp.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");tmp.replace(a.out)
    print(json.dumps(z))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prefix",required=True)
    p.add_argument("--lexical-prefix")
    p.add_argument("--split",choices=("dev","held"),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
