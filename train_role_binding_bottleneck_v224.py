"""Force learned question-to-role mixture rather than optional role feature."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from experiment_queue import atomic,read
from train_single_transfer_semantics_v222 import build,score,QS
NEW=(
 ("{d} entrusted {n} {u} to {r}","{r} took possession of {n} {u} from {d}"),
 ("{d} forwarded {n} {u} to {r}","{r} took custody of {n} {u} from {d}"),
 ("{d} supplied {n} {u} to {r}","{r} took delivery of {n} {u} from {d}"),
 ("{d} transferred {n} {u} into the custody of {r}","{r} was supplied with {n} {u} by {d}"),
 ("the delivery of {n} {u} was from {d} for {r}","into the custody of {r} went the {n} {u} from {d}"),
)
QUERIES=("what difference did this leave in the stock of {e}","give the net inventory change for {e}","how did the holdings of {e} change")
def data():
    ds={"fit":build("fit",480,22403),"known":build("fit",95,22407),
        "shifted":build("shifted",110,22411,forms=NEW,query_forms=QUERIES)}
    forbidden={g[0] for k,n,s in (("fit",420,22231),("anchor",100,22237),("syntax",100,22241)) for g in build(k,n,s)}
    seen=set()
    for k,v in ds.items():
        filt=[r for r in v if r[0] not in forbidden and r[0] not in seen]
        assert len(filt)>=int(len(v)*.95)
        seen|={r[0] for r in filt};ds[k]=filt
    return ds
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--threads",required=True,type=int,choices=(1,))
    p.add_argument("--out",required=True,type=Path);p.add_argument("--arm",choices=("direct","bottleneck"))
    p.add_argument("--seed",type=int,choices=(37,83));a=p.parse_args()
    ds=data();seals={k:sha256(json.dumps(v).encode()).hexdigest() for k,v in ds.items()}
    if not a.arm:
        atomic(a.out,dict(admitted=True,seals=seals,groups={k:len(r) for k,r in ds.items()}));raise SystemExit
    assert seals==read(a.out.with_name("v224-role-bottleneck-seal.json"))["seals"]
    atomic(a.out,dict(seals=seals,**score(a,ds,bottleneck=a.arm=="bottleneck")))
