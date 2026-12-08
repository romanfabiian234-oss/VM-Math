"""V11 replay diagnostic tied to the original independent V9 DEV topology."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from audit_transfer_semantic_retention import evaluate
from experiment_queue import atomic


def run(a):
    import torch
    from neural_transfer_story_frames import Model, collate
    from neural_transfer_frames_semantic_warmup import prepare
    from train_neural_transfer_frames_semantic_v9 import load_model as load_v9
    from train_neural_transfer_frames_replay_v11 import load_model as load_v11
    from vm_transfer_atomic_semantic_data import atomic_rows
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    rows=list(atomic_rows(a.seed+900,parents=72,split='dev'))
    prep=prepare(rows)
    base=a.root/f'transfer-semantic-v9-fit-aligned-{a.seed}'
    warm=base/'warmup.pt'
    native=torch.load(warm,map_location='cpu',weights_only=True)
    warm_sha=sha256(warm.read_bytes()).hexdigest()
    warm_net=Model().eval()
    warm_net.load_state_dict(native['model'],strict=True)
    v9,cfg=load_v9(base/'weights.npz')
    if native['contract']!=cfg or cfg['seed']!=a.seed or cfg['arm']!='aligned':
        raise ValueError('incorrect original warmup control')
    results=dict(warm=evaluate(warm_net,prep,rows,collate,torch),
                 sequential=evaluate(v9,prep,rows,collate,torch))
    checks={'warmup_sha256':warm_sha,'sequential':sha256((base/'weights.npz').read_bytes()).hexdigest()}
    for arm in ('aligned','swapped'):
        path=a.root/f'transfer-replay-v11-fit-{arm}-{a.seed}'/'weights.npz'
        model,cfg=load_v11(path)
        if cfg.get('warmup_sha256')!=warm_sha or cfg['arm']!=arm or cfg['seed']!=a.seed:
            raise ValueError('V11 arm is not initialized from matched warm state')
        results[arm]=evaluate(model,prep,rows,collate,torch)
        checks[arm]=sha256(path.read_bytes()).hexdigest()
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(seed=a.seed,results=results,checkpoints=checks,dev_sha256=prep.input_digest,
                      dev_label_sha256=prep.label_digest,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                      methodology='unchanged V9 original DEV; raw text inference; exact direction/position checks offline'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
