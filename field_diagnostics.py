"""Post-hoc diagnosis of separately learned field coordinates; no training."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from field_phase import Field, atomic, learn_zero, panel, tree


def restore(path, p, zero):
    model=Field(p,zero)
    with np.load(path,allow_pickle=False) as weights:
        model.load_state_dict({key:torch.from_numpy(weights[key]) for key in model.state_dict()})
    return model


@torch.no_grad()
def separation(model):
    z=model.prototypes().flatten()
    d=(z[:,None]-z[None,:]).abs()
    d.fill_diagonal_(float("inf"))
    # Closest two prototypes, as a fraction of uniform spacing on the circle.
    step=2*np.sin(np.pi/len(z))
    return float(d.min()/step)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--weights",required=True,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(1)
    clock=time.process_time()
    doc=json.loads(args.source.read_text())
    p,problem=doc["p"],doc["problem"]
    table,split=panel(p,problem)
    zero=learn_zero(table,split==0)
    rows=[]
    for row in doc["trials"]:
        if row["kind"]!="dual" or row["restarts"]!=4:
            continue
        seed=row["seed"]
        bank=[restore(args.weights/f"field-{p}-{problem}-dual-{seed}-4-{i}.npz",p,zero) for i in range(4)]
        dev=[[atomic(m,table,split,1,o)[0] for o in range(2)] for m in bank]
        chosen=[max(range(len(bank)),key=lambda i:dev[i][o]) for o in range(2)]
        combo=Field(p,zero)
        combo.add.load_state_dict(bank[chosen[0]].add.state_dict())
        combo.mul.load_state_dict(bank[chosen[1]].mul.state_dict())
        rows.append({"seed":seed,"chosen_joint":row["chosen"],"chosen_independent":chosen,
                     "dev_add_mul":dev,"min_relative_spacing_add_mul":[[separation(m.add),separation(m.mul)] for m in bank],
                     "accepted_test_add_mul_sub_div":[atomic(combo,table,split,2,o) for o in range(4)],
                     "inverse_depth6":tree(combo,table,split,6,"inverse",problem+1517+6)})
    args.out.write_text(json.dumps({"p":p,"problem":problem,"post_hoc":True,"cpu_s":time.process_time()-clock,"trials":rows},indent=2)+"\n")
if __name__=="__main__":
    main()
