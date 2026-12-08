"""Rebuild fit exposures for modulus-31 teacher-fed models; no new inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from train_neural_affine_register import BATCH,sample


def reconstructed(seed,steps):
    seen=Counter()
    for step in range(1,steps+1):
        n=(step-1)%4+1
        rng=np.random.default_rng(np.random.SeedSequence([830171,seed,step]))
        (x,o,k,y),_=sample(n,BATCH,rng,"fit",modulus=31)
        start=torch.cat((x[:,None],y[:,:-1]),dim=1)
        seen.update(zip(start.flatten().tolist(),o.flatten().tolist(),k.flatten().tolist(),strict=True))
    return seen


def described(z):
    if not z:return dict(n=0,quantiles=None)
    bounds=[float(x) for x in np.quantile(z,[0,.1,.25,.5,.75,.9,1])]
    return dict(n=len(z),mean=sum(z)/len(z),quantiles=bounds)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    raw=a.certificate.read_bytes()
    cert=json.loads(raw)
    if cert.get("modulus")!=31:raise ValueError("wrong certificate")
    universe={(s,o,k) for s in range(31) for o in range(4) for k in range(0 if o<2 else 1,31)}
    by_seed={}
    for seed in (37,83):
        z=reconstructed(seed,1600)
        errors={tuple(f[n] for n in ("start","operation","arg"))
                for f in cert["results"][f"{seed}:teacher"]["routes"]["hard"]["failures"]}
        if not errors<=universe or set(z)!=universe:raise ValueError("unexpected coverage or certificate entries")
        out={}
        for name,ops in (("plusminus",(0,1)),("timesdivide",(2,3)),("all",(0,1,2,3))):
            subset={p for p in universe if p[1] in ops}
            hits=[z[p] for p in sorted(subset-errors)]
            misses=[z[p] for p in sorted(subset&errors)]
            lowest=float(np.quantile([z[p] for p in sorted(subset)],.25))
            out[name]=dict(correct=described(hits),wrong=described(misses),low_quartile_cutoff=float(lowest),
                           correct_in_low_quartile=sum(x<=lowest for x in hits),
                           wrong_in_low_quartile=sum(x<=lowest for x in misses))
        by_seed[str(seed)]=dict(total_exposures=sum(z.values()),distinct=len(z),slices=out)
    return dict(results=by_seed,source_sha256=sha256(raw).hexdigest(),scope="Observational reconstruction, not new fit or held correctness",
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--certificate",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
