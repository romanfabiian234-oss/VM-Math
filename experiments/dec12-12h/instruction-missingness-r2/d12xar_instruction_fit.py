"""Fixed TRAIN-only matched fits with state commitments before held forecasts."""
import argparse,json,time,platform
from pathlib import Path
from hashlib import sha256
import d12xar_instruction_model as M
from d12xar_instruction_model import D,torch,np
def run(out,t):
    start=time.time();M.setup(t)
    pre=out.parent/'d12xar-instruction-check-v2.json'
    assert D.sha(pre)=='de78a5d968b6c1d14f6f2c4750655364493b592e17a405392ad41a8199211049'
    assert D.sha(M.__file__)==json.loads(pre.read_bytes())['model_sha']
    torch.optim.AdamW([torch.zeros(1,requires_grad=True)],lr=.006,foreach=False)
    records=[]
    progress=out.with_suffix('.progress.private.jsonl')
    for h,seed in enumerate(D.SEEDS):
        packet=M.pin(out.parent,seed);steps=M.steps(packet)
        clone=[];prior=set()
        order=D.ARMS[4*h:]+D.ARMS[:4*h]
        for arm in order:
            st=time.time()
            net,init,loss=M.fit(packet,steps,arm,seed)
            end=time.time()
            assert len(loss)==192 and np.isfinite(loss).all()
            prior.add(init)
            if arm in ('clean','full_group'):clone.append(M.net_digest(net))
            fixture=M.forecast(net,steps[0],arm)
            file=out.with_suffix(f'.{seed}.{arm}.private.npz')
            with file.open('xb')as f:np.savez(f,**M.state(net),fixture=fixture,loss=loss)
            H=D.sha(file);r=M.restore(file,H)
            assert M.net_digest(net)==M.net_digest(r)
            assert np.array_equal(M.forecast(r,steps[0],arm),fixture)
            item=dict(seed=seed,arm=arm,start=st,stop=end,fit=end-st,init=init,params=sum(x.numel()for x in net.parameters()),
                state=M.net_digest(net),archive=H,bytes=file.stat().st_size,fixture=sha256(fixture.tobytes()).hexdigest(),
                schedule_tokens=steps.numel(),steps=len(loss))
            records.append(item)
            with progress.open('a')as f:f.write(json.dumps(item,sort_keys=True)+'\n')
        assert len(prior)==1 and len(clone)==2
    return dict(route='instruction-matched-train-only',source_sha=D.sha(__file__),model=D.sha(M.__file__),data=M.DATA,
       preflight=D.sha(pre),protocol=D.sha('d12xar_instruction_protocol.md'),start=start,stop=time.time(),
       python=platform.python_version(),torch=str(torch.__version__),threads=torch.get_num_threads(),
       interop=torch.get_num_interop_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
       numpy=np.__version__,progress=D.sha(progress),records=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);args=p.parse_args()
    r=run(args.out,args.threads)
    with args.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)

