"""Apply frozen CG3 states to inputs only. Saves full logits and marginals before evaluation."""
from pathlib import Path
from collections import defaultdict
import argparse,datetime,hashlib,json,time
import numpy as np
import d12xa3_cgmodel as M
H=M.H;G=M.G;D=M.D
assert H(Path(M.__file__))=='9708a8dfa11ec3cc6131d118be7b8bad889f8f789573435dd8526198ab6426e8'
stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()

def frames(held):
    assert H(held)==M.HASH['held']
    # Input record protocol places samples last. Discard unparsed integer ranks/labels.
    buckets=defaultdict(list)
    for line in held.read_bytes().splitlines():
        j=line.index(b',[[',line.index(b'["')+1)
        seed,n,m,style,i,x,s,cues=json.loads(line[:j]+b']')
        buckets[seed,n,m].append((style,x,s,cues))
    return {k:M.Frame(k[1],k[2],b)for k,b in buckets.items()}

def forecast(held,states_file,out,expected):
    assert H(states_file)==expected
    states=json.loads(states_file.read_bytes())
    assert len(states)==36
    start=stamp();frs=frames(held);results={};times={}
    sig=hashlib.sha256()
    for name,record in states.items():
        seed=int(name.split('_')[0][1:])
        w=np.asarray(record['w'],dtype=float)
        assert w.astype('<f8').tobytes().hex()==record['bytes_le']
        t=time.perf_counter()
        for (s,n,m),f in frs.items():
            if seed!=s:continue
            key=f'{name}_{n}_{m}_'
            z=f.logits(w)
            ln,mu=D.infer(z,f.ok,n)
            _,g=D.decode(z,f.ok,n)
            arrays={'z':z,'ln':ln,'mu':mu,'map':g.astype('u1'),'role':mu.argmax(2).astype('u1')}
            for suffix,array in arrays.items():
                k=key+suffix;results[k]=array
                sig.update(k.encode());sig.update(array.tobytes())
        times[name]=time.perf_counter()-t
    assert len(results)==36*6*5
    locked=stamp()
    file=out.with_suffix('.npz')
    with file.open('xb')as fp:np.savez_compressed(fp,**results)
    return dict(route='withheld shape forecasts locked without sample labels or metrics',source_sha=H(Path(__file__)),states_sha=H(states_file),raw_sha=sig.hexdigest(),npz_sha=H(file),start=start,computed=locked,sealed=stamp(),times=times,arrays=len(results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--held',type=Path);p.add_argument('--state-file',type=Path);p.add_argument('--expected',required=True);a=p.parse_args()
    a.out.write_text(json.dumps(forecast(a.held or a.out.with_name('d12xa3-cgdata.held.jsonl'),a.state_file or a.out.with_name('d12xa3-cgfit.states.json'),a.out,a.expected),sort_keys=True,indent=1))
