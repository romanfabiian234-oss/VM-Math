"""Train bounded CPU runs from random initialization with atomic, exact resume."""
import argparse
import hashlib
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np

from tasks import training_pool
from vmmath import init, features, loss_grad


def atomic_npz(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".checkpoint-",delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **values)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def train(path, *, seed, style, depth, expanded, until, resume=False, report=None):
    source = sorted(set(training_pool(expanded)))
    fingerprint = hashlib.sha256(json.dumps(source).encode()).hexdigest()
    x = np.stack([features(s,style) for s,_ in source])
    y = np.array([i for _,i in source],np.int64)
    meta = {"schema":1,"seed":seed,"style":style,"depth":depth,
            "expanded":expanded,"train_sha256":fingerprint,"unique_rows":len(y),
            "optimizer":"adam","learning_rate":0.003,"batch_size":48}
    p = init(seed)
    moments = {k:np.zeros_like(v) for k,v in p.items()}
    variances = {k:np.zeros_like(v) for k,v in p.items()}
    step = 0
    if resume:
        with np.load(path,allow_pickle=False) as a:
            state = json.loads(str(a["meta"]))
            for k,v in meta.items():
                if state.get(k) != v: raise ValueError(f"resume contract changed: {k}")
            step = state["step"]
            for k in p:
                p[k],moments[k],variances[k] = a["p_"+k],a["m_"+k],a["v_"+k]
    elif path.exists():
        raise FileExistsError(f"{path} exists; use --resume")
    if until <= step:
        raise ValueError("target step must exceed saved step")
    start_at, begin, cpu = step,time.perf_counter(),time.process_time()
    loss = None
    did_save = False
    for step in range(step+1,until+1):
        # Each step's sample is a pure function of seed and absolute index.
        i = np.random.default_rng(np.random.SeedSequence([seed,step])).integers(len(y),size=48)
        loss,g = loss_grad(p,x[i],y[i],depth)
        if not np.isfinite(loss): raise FloatingPointError("non-finite loss")
        for k in p:
            m,v = moments[k],variances[k]
            m *= .9; m += .1*g[k]
            v *= .999; v += .001*g[k]**2
            p[k] -= .003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        if step == until or step % 500 == 0:
            atomic_npz(path, {"meta":json.dumps(meta|{"step":step}),
                             **{"p_"+k:v for k,v in p.items()},
                             **{"m_"+k:v for k,v in moments.items()},
                             **{"v_"+k:v for k,v in variances.items()}})
            did_save = True
    result = meta|{"from_step":start_at,"to_step":step,"last_loss":loss,
                   "wall_seconds":time.perf_counter()-begin,"cpu_seconds":time.process_time()-cpu,
                   "peak_rss_mib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   "parameters":sum(v.size for v in p.values()),"weights_float32_bytes":sum(v.nbytes for v in p.values()),
                   "inference_parameters":sum(v.size for k,v in p.items() if depth>1 or not k.startswith("rec")),
                   "checkpoint_saved":did_save,"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    if report: report.write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--report",type=Path)
    p.add_argument("--style",choices=("bag","ordered"),default="ordered")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--depth",type=int,choices=(1,2,3),default=3)
    p.add_argument("--steps",type=int,default=1500)
    p.add_argument("--expanded",action="store_true")
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    print(json.dumps(train(a.out,seed=a.seed,style=a.style,depth=a.depth,
                           expanded=a.expanded,until=a.steps,resume=a.resume,report=a.report)))
