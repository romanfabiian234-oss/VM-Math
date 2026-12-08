"""Evaluate the new typed ordered scorer and a shared-eligibility lexical control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from audit_neural_unit_program_benchmark import evaluate_panel,load_panel
from neural_unit_program_contract import identity
from vm_unit_program_training_data import training_rows


def run(a):
    from train_neural_unit_ordered_linker import typed_programs
    cpu=process_time()
    expected_sizes={}
    if a.split=="original_dev":
        source=training_rows(900+a.seed,count=24,split="dev")
    elif a.split=="variation_dev":
        from vm_unit_program_domain_variation import variation_rows
        source=variation_rows(900+a.seed,count=24,split="dev")
    else:
        rows=load_panel(a.inputs,a.inputs_sha)
        gold=load_panel(a.key,a.key_sha)
        if len(rows)!=a.expected_rows:
            raise ValueError("fresh independent inventory differs from preregistration")
        if len({r["parent"] for r in rows})!=a.expected_parents:
            raise ValueError("independent parents differ from preregistration")
        expected_sizes=dict(total_rows=len(rows),independent_parents=len({r["parent"] for r in rows}))
    if a.split!="fresh":
        rows=[{k:r[k] for k in ("id","parent","story","query","candidates")} for r in source]
        gold=[{k:r[k] for k in ("id","parent","family","program","answer")} for r in source]
    meta=None
    runtime=None
    if a.mode=="lexical":
        from neural_unit_program_lexical import score_row as lexical
        scorer=lambda q:lexical(q,programs=typed_programs(q))
    elif a.mode=="trained":
        import torch
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        from train_neural_unit_ordered_linker import load_linker, score_row
        m,meta=load_linker(a.weights)
        if meta["seed"]!=a.seed:raise ValueError("ordered weights at incorrect seed")
        runtime=sha256(a.weights.read_bytes()).hexdigest()
        scorer=lambda q:score_row(m,q)
    else:
        scorer=None
    z=evaluate_panel(rows,gold,scorer,inventory_fn=lambda row:{identity(x) for x in typed_programs(row)})
    counts=z["results"]["total"]
    z.update(config=meta,mode=a.mode,split=a.split,seed=a.seed,independent=a.split=="fresh",
             fixture_sha256=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
             inputs_sha=a.inputs_sha,key_sha=a.key_sha,weights_sha256=runtime,expected_sizes=expected_sizes,
             gate=counts["positive"]>0 and counts["coverage"]>=counts["positive"]-1 and
                  all(v["coverage"]>=v["positive"]-1 for k,v in z["results"].items() if k!="total"),
             cpu_seconds=process_time()-cpu)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");p.replace(a.out)
    print(json.dumps({k:z[k] for k in ("mode","split","results","gate")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("original_dev","variation_dev","fresh"),required=True)
    p.add_argument("--mode",choices=("coverage","lexical","trained"),required=True)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--key",type=Path)
    p.add_argument("--inputs-sha")
    p.add_argument("--key-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--expected-parents",type=int)
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="trained") or (a.split=="fresh" and not all(
         (a.inputs,a.key,a.inputs_sha,a.key_sha,a.expected_rows,a.expected_parents))):
        p.error("missing checkpoint or independent seals")
    run(a)
