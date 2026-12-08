"""Find which quantized tensors change the p31 classification, without refitting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_affine_register_transfer import load
from audit_quantized_affine_register import restore
from fit_affine_readout import collect,measure
from fit_affine_zero_extension import full_domain


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    x,y=full_domain()
    fp,v=load(a.original)
    source=sha256(a.original.read_bytes()).hexdigest()
    int4,w=restore(a.quantized,source)
    if w["mode"]!="int4" or not v.get("typed_multiply_by_zero"):raise ValueError("unmatched quantization probe")
    a0={k:t.detach().clone() for k,t in fp.state_dict().items()}
    a4={k:t.detach().clone() for k,t in int4.state_dict().items()}
    changed={k for k in a0 if not torch.equal(a0[k],a4[k])}
    if not changed or set(a0)!=set(a4):raise ValueError("checkpoint keys differ")
    groups={"float32":set(),"int4":changed,"feature_layers":{k for k in changed if not k.startswith("out.")},
            "output_layer":{k for k in changed if k.startswith("out.")}}
    groups.update({k:{k} for k in sorted(changed)})
    out={}
    for group,names in groups.items():
        fp.load_state_dict({k:a4[k] if k in names else a0[k] for k in a0})
        z=collect(fp,x)[1]
        q=measure(z,y)
        out[group]=dict(q,changed_tensors=sorted(names))
    return dict(seed=v["seed"],original_sha256=source,quantized_sha256=sha256(a.quantized.read_bytes()).hexdigest(),
                results=out,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c,
                scope="exhaustive one-step diagnosis; no refit and no timing comparisons")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",required=True,type=Path)
    p.add_argument("--quantized",required=True,type=Path)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
