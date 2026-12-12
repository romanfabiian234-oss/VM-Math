"""Single registered CG3 fit. No held path is loaded by this process."""
from pathlib import Path
import argparse,json,platform,time,datetime
import numpy as np
import d12xa3_cgmodel as M
H=M.H;G=M.G
assert H(Path(M.__file__))=='9708a8dfa11ec3cc6131d118be7b8bad889f8f789573435dd8526198ab6426e8'
stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
def fit(train,out):
    started=stamp()
    sets=M.load(train,'train')
    states={};report=[]
    for seed in G.SEEDS:
        for k,teacher in enumerate(G.TEACHERS):
            for arm in G.ARMS:
                key=f's{seed}_{teacher}_{arm}'
                t=time.perf_counter()
                parts=[M.Loss(fr,g[:,k],arm) for fr,g in sets[seed]]
                w,history=M.bfgs(parts)
                elapsed=time.perf_counter()-t
                assert len(history)==40 and np.isfinite(w).all()
                fixture=parts[0].frame.logits(w)[:4].copy()
                Mobj,Mgrad=M.objective(parts,w)
                states[key]=dict(w=w.tolist(),bytes_le=w.astype('<f8').tobytes().hex(),history=history,
                  fixture_le=fixture.astype('<f8').tobytes().hex(),fixture_shape=fixture.shape,
                  objective=Mobj,gradient=Mgrad.tolist(),converged=bool(np.max(np.abs(Mgrad))<1e-5))
                report.append(dict(key=key,seconds=elapsed,completed=stamp()))
    path=out.with_suffix('.states.json')
    path.write_text(json.dumps(states,separators=(',',':'),sort_keys=True,allow_nan=False))
    return dict(route='one registered matched extrapolation study, TRAIN only',source_sha=H(Path(__file__)),numpy=np.__version__,python=platform.python_version(),start=started,end=stamp(),states_sha=H(path),train_sha=H(train),fits=report,total=len(states),converged=sum(s['converged']for s in states.values()),updates=len(states)*40)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--train',type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(fit(a.train or a.out.with_name('d12xa3-cgdata.train.jsonl'),a.out),sort_keys=True,indent=1))
