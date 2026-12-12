"""MA3 deterministic benchmark recipe. Every supplied input is a valid connected transcript.
Sums are additive source scores, not claimed calibrated action/posterior estimates.
"""
import argparse,json,random,itertools,hashlib,platform
from pathlib import Path
DEPTHS=(2,3,4,5,6,8,10,12,16)
PROTOCOL=dict(scope='positive n6 source slots; all exact nonnegative 2..16-step markers within range, equal-value chronological matches, every prefinal register used, reuse allowed. Illegal logits rejected even if masked.',
    target='maximize exact real sum of finite supplied binary64, choose first source-ID tuple at mathematical ties. No partition. No preprocessing/cached features supplied.',
    comparison='Strong scalar exact DP to m10, frozen vectorized FP64 DP to m6 (batch 1 and 32), independent float Hungarian outside strict tie order. For m12/16 exact primal-dual certificates, no exact DP speed ratio.',
    trials='32 inputs per cell, rotated order over 5 warm trials, cold first call recorded separately, time validation+mask+action from tuples. No interpreter/data loading in timings; no scientific adoption or retiming by observed winner.',
    generator='Random seed MA3/<m>/<layout>/<kind>/<index>; inclusive ordered n6 physical tuple. Positive 1..3. No train split or labels.',
    safety='Bounded synthetic experiments only. No fitted models, held test, external files or deployment claims.')
OPS=tuple((a,k,b,y) for a in range(1,4)for k in range(3)for b in range(1,4)
          for y in ((a+b,a-b,a*b)[k],)if 1<=y<=3)
def sample(m,style,kind,i):
    rng=random.Random(f'MA3/{m}/{style}/{kind}/{i}')
    if style=='flat':x=[1]*6;s=[(1,2,1,1)]*m
    else:
        x=[1,1,2,2,3,3];rng.shuffle(x);s=[]
        for _ in range(m):
            s.append(rng.choice([r for r in OPS if not s or s[-1][-1] in r[::2]]))
    score=lambda:(rng.randint(-24,24)/16 if kind=='grid' else (rng.getrandbits(53)-2**52)/2**51)
    z=[[score().hex()for j in range(6+m-1)]for t in range(2*m)]
    return [m,style,kind,i,x,s,z]
def records():
    for a in itertools.product(DEPTHS,('flat','mixed'),('grid','continuous'),range(32)):
        yield json.dumps(sample(*a),separators=(',',':')).encode('ascii')+b'\n'
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frame(line):
    m,layout,kind,i,x,s,z=json.loads(line)
    return (m,layout,kind,i),(tuple(x),tuple(map(tuple,s)),tuple(tuple(map(float.fromhex,r))for r in z))
def verify(out):
    path=out.with_suffix('.jsonl')
    with path.open('xb')as f:
        for line in records():f.write(line)
    count=0
    with path.open('rb')as f:
        for line in records():
            assert f.readline()==line
            header,(x,s,z)=frame(line)
            assert all(s[j][-1] in s[j+1][::2] for j in range(len(s)-1))
            assert len(z)==2*len(s) and all(len(r)==len(x)+len(s)-1 for r in z)
            count+=1
        assert count==1152 and f.read(1)==b''
    return dict(route='MA3 portable generated input recipe, exact bytes verified',source_sha=H(Path(__file__)),python=platform.python_version(),protocol=PROTOCOL,sha=H(path),bytes=path.stat().st_size,rows=count)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);a=p.parse_args()
    a.out.write_text(json.dumps(verify(a.out),sort_keys=True,indent=1))
