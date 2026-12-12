"""Experiment-specific reproducibility guard. Run from a clean process.
An NPZ is accepted only with trusted, separately pinned SHA256. Do not use
untrusted archives; strict state and replay matching are compatibility tests,
not a substitute for provenance. Uses authored synthetic training fixtures.
"""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import torch
import d12xa_scope_api as P

def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')

def digest(file):return sha256(Path(file).read_bytes()).hexdigest()
def state(models):
    return {str(i)+':'+k:v.detach().cpu().numpy()for i,m in enumerate(models)for k,v in m.state_dict().items()}
def signature(models):
    return {k:sha256(v.tobytes()).hexdigest()for k,v in state(models).items()}
def save(models,file):
    with Path(file).open('xb')as f:np.savez(f,**state(models))
    return digest(file)

def load(file,expected):
    if not expected or digest(file)!=expected:raise ValueError('archive mismatch')
    width=P.I.L.pack([r['t']for r in P.A.records(P.A.TRAIN)[:1]],'full')[0].shape[1]
    models=[P.O.Pointer(width).eval()for _ in P.O.SEEDS]
    with np.load(file,allow_pickle=False)as packed:
        if sorted(packed.files)!=sorted(state(models)):raise ValueError('unexpected names')
        for i,m in enumerate(models):
            record={}
            for k,v in m.state_dict().items():
                a=packed[str(i)+':'+k]
                if a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all():raise ValueError('tensor contract')
                record[k]=torch.from_numpy(a)
            m.load_state_dict(record,strict=True)
    return tuple(models)

def evidence(models):
    panels=P.I.views()
    modes={k:P.X.test(models,panels,k)for k in ('full','adjacent','rotate','scope')}
    for key in ('flags','edges','drop_edges'):
        modes['scope_'+key]=P.X.test(models,panels,'scope',key)
    train=P.A.records(P.A.TRAIN)
    ts=[r['t']for r in train]
    pack=P.I.L.pack(ts,'full')
    # Raw outputs on authored TRAIN subset, not from any held challenge.
    with torch.inference_mode():
        logits=[sha256(m(*pack)[0].numpy().tobytes()).hexdigest()for m in models]
    return dict(views=modes,logits=logits,
        training=P.A.B.fingerprint([(r['t'],r['label'])for r in train]),
        channel_inputs=[sha256(x.numpy().tobytes()).hexdigest()for x in pack])

def runtime():
    return dict(python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
        precision=torch.get_float32_matmul_precision(),seeds=list(P.O.SEEDS),updates=P.O.STEPS)

def export(out):
    models,pins=P.train()
    dataset=evidence(models)
    archive=save(models,out);again=load(out,archive)
    if signature(models)!=signature(again) or dataset!=evidence(again):raise ValueError('replay')
    try:load(out,'0'*64)
    except ValueError:pass
    else:raise ValueError('bad digest accepted')
    return dict(route='prospective_scope_cpu1',archive=archive,evidence=dataset,history=pins,runtime=runtime(),
         state=signature(models),source={s.name:digest(s)for s in Path('.').glob('d12*.py')if s.stem in sys.modules})

