"""Measure focus-trained routers on the unchanged presealed author packet."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from audit_fraction_author_holdout import generate,score
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells
from train_discrete_rational import Local
from train_fraction_focus import FocusRouter
from train_fraction_history import History,pack as history_pack
from train_fraction_word_router import packed


def run(a):
    x,y=(p.read_bytes() for p in (a.inputs,a.labels))
    if sha256(x).hexdigest()!="09d6a2ea36a072a90294223c855bd906b2e66e5c57d28a9adfc00b68cca659a1" or sha256(y).hexdigest()!="d8f8b1aef0e552bcd060890abf640bf91ae6460d210d5e240d0192a9034a8859":
        raise ValueError("original packet seal mismatch")
    examples,keys=json.loads(x),json.loads(y)
    maps={}
    for w in a.routers:
        r,m=public_model(w);n=m["seed"]
        router=(History() if a.history else FocusRouter(m["arm"])).eval();router.load_state_dict(r)
        def resolve(k,cls):
            path=a.base/k
            state,info=public_model(path)
            model=cls().eval();model.load_state_dict(state)
            return model,info,sha256(path.read_bytes()).hexdigest()
        cells,_,cell_hash=resolve(f"neural-gcd-discrete-v1-{n}-step600.npz",Cells)
        gate,gate_meta,gate_hash=resolve(f"neural-division-fraction-v1-{n}-step350.npz",Gate)
        local,local_meta,_=resolve(f"neural-rational-algebra-v1-{n}-step360.npz",Local)
        if local_meta["gcd_weights_sha256"]!=cell_hash or gate_meta["gcd_weights_sha256"]!=cell_hash or local_meta["division_gate_sha256"]!=gate_hash:
            raise ValueError("wrong arithmetic checkpoint lineage")
        results=generate(router,examples,(cells.compiled(),gate.compiled(),*local.compile()),
                         packer=history_pack if a.history else packed)
        maps[f'{n}-{m["arm"]}']=score(results,keys)|{"router_sha256":sha256(w.read_bytes()).hexdigest()}
    return dict(full_original_question=True,used_for_training=False,source_groups=len({v["source_group"] for v in keys.values()}),
                input_sha256=sha256(x).hexdigest(),labels_sha256=sha256(y).hexdigest(),answers=maps)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True);p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True);p.add_argument("routers",nargs="+",type=Path)
    p.add_argument("--history",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a),indent=2,allow_nan=False))
