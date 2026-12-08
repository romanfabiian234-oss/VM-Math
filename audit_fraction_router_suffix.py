"""Isolate pedagogical suffix and unseen grammar errors in a frozen word router."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from audit_fraction_author_holdout import generate,score
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells
from train_discrete_rational import Local
from train_fraction_word_router import Router,assess,hashes,one,packed,words

SUFFIX="Explain or show your reasoning."
TRAIL=re.compile(r"\s+explain or show your reasoning\.?\s*$",re.I)


def strips(s):
    return TRAIL.sub("",s)


def synthetic():
    for name,seed,held in (("new_instances",330411,False),("unfamiliar_form",330491,True)):
        rng=np.random.default_rng(seed)
        rows=[one(rng,j%3,held=held) for j in range(768)]
        suffix=[(s+" "+SUFFIX,a,r) for s,a,r in rows]
        back=[(strips(s),a,r) for s,a,r in suffix]
        if back!=rows:
            raise ValueError("suffix restoration changed the task")
        yield name,rows,suffix


def token_audit(model,rows):
    z,*_=packed(rows)
    n=[len(words(x)) for x,_,_ in rows]
    get=sum(int((y==1).sum()) for y in z)
    result=assess(model,rows)
    with torch.inference_mode():
        x,p,k,*_=packed(rows)
        pred=model(x,p,k)[0].argmax(1)
    return result|dict(unknown=get,total_tokens=sum(n),
                       op_predicted=pred.bincount(minlength=3).tolist(),seal=hashes(rows))


def run(c):
    raw=c.inputs.read_bytes();label_bytes=c.labels.read_bytes()
    if sha256(raw).hexdigest()!="09d6a2ea36a072a90294223c855bd906b2e66e5c57d28a9adfc00b68cca659a1" or sha256(label_bytes).hexdigest()!="d8f8b1aef0e552bcd060890abf640bf91ae6460d210d5e240d0192a9034a8859":
        raise ValueError("unrecognized original author test")
    raw=json.loads(raw);label=json.loads(label_bytes)
    stripped=[r|{"question":strips(r["question"])} for r in raw]
    syn=list(synthetic())
    outputs={}
    for p in c.routers:
        state,meta=public_model(p);router=Router(meta["arm"]).eval();router.load_state_dict(state)
        seed=meta["seed"]
        def load(model,path):
            m=model().eval();a,_=public_model(c.base/path);m.load_state_dict(a);return m
        backend=(load(Cells,f"neural-gcd-discrete-v1-{seed}-step600.npz").compiled(),
                 load(Gate,f"neural-division-fraction-v1-{seed}-step350.npz").compiled(),
                 *load(Local,f"neural-rational-algebra-v1-{seed}-step360.npz").compile())
        outputs[f'{seed}-{meta["arm"]}']=dict(
            synthetic={k:dict(bare=token_audit(router,a),scaffold=token_audit(router,b)) for k,a,b in syn},
            author_diagnostic=score(generate(router,stripped,backend),label))
    return dict(scaffold_fixture=SUFFIX,no_refit=True,outcomes=outputs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True);p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True);p.add_argument("routers",type=Path,nargs="+")
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a),indent=2,allow_nan=False))
