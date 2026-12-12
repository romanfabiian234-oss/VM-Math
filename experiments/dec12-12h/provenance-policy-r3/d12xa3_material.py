"""Byte-exact, deterministic synthetic family materialization and replay. No private input."""
from pathlib import Path
import sys,json,hashlib,platform,argparse
import d12xa3_family as F
P=F.P
assert P.H(Path(F.__file__))=='ac89044f99f9a2a60958cef13149374e5fbacf8f7a93f0689d31a503a9207a7a'
CASES='910d3b71ca40ee8ba5fc34f4b6aa9b1ce8db35d422ae482e4cf925ee81092e81'
def records():
    for x,s in F.transcripts():
        kind,t=F.admitted(x,s)
        if t is None:continue
        yield F.line(x,s),json.dumps([x,s,t.X,t.label],ensure_ascii=True,separators=(',',':')).encode('ascii')+b'\n'

def replay(out):
    data=out.with_suffix('.inputs.jsonl')
    labels=out.with_suffix('.labeled.jsonl')
    if data.exists() or labels.exists():raise ValueError('new destination required')
    with data.open('xb') as a,labels.open('xb') as b:
        for sample,labeled in records():
            a.write(sample);b.write(labeled)
    assert P.H(data)==CASES
    count=0
    with data.open('rb') as a,labels.open('rb') as b:
        for sample,labeled in records():
            assert a.readline()==sample and b.readline()==labeled
            count+=1
        assert count==8870 and a.read(1)==b.read(1)==b''
    return dict(route='synthetic attachment byte-for-byte regeneration',source_sha=P.H(Path(__file__)),python=platform.python_version(),implementation=platform.python_implementation(),files={p.name:P.H(p)for p in (Path(F.__file__),Path(P.__file__),Path(F.A.__file__))},inputs_sha=P.H(data),labeled_sha=P.H(labels),bytes=[data.stat().st_size,labels.stat().st_size],lines=count,replayed='exact all bytes of both JSONL files including final LF',schema=['observed x, ordered marker tuples','observed x, ordered marker tuples, ordered source-ID assignments, aligned sparse polynomial labels'],split='none: exhaustively observed transcripts',masks='identity; no held material, no dropout',seed=None)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);a=p.parse_args()
    a.out.write_text(json.dumps(replay(a.out),sort_keys=True,indent=1),encoding='utf-8')
