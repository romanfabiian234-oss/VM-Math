"""Deterministic CPU-only verifier for three generated test receipts.
With expected aggregate files and source tree in one folder:
python d12xar_verify_rank.py
"""
import argparse,hashlib,json
from pathlib import Path
import d12xar_orbit_code as C
import d12xar_orbit_distance as D
import d12xar_symbol as S

PIN={'d12xar-orbit-code':'bc5bde8135bd6209edb5ecdf2dec1143d3f1ce0bd8be418a110d310c465fe6ea',
'd12xar-orbit-distance':'3342ec56fee1c2b210cb32205a9099487f4a2984d20e7dcf15b58fa114c2797d',
'd12xar-symbol':'83650f80ce70031dd725a666b13d9bfe045c3ba844a9b8eb251f51dd2929a633'}
def verify(folder):
    if not __debug__:raise RuntimeError('assertions required')
    sources={}
    for key,m in zip(PIN,(C,D,S),strict=True):
        b=(folder/(key+'.json')).read_bytes()
        if hashlib.sha256(b).hexdigest()!=PIN[key]:raise ValueError('receipt mismatch '+key)
        expected=json.loads(b)
        actual=json.loads(json.dumps(m.run()))
        if expected!=actual:raise ValueError('replay discrepancy '+key)
        sources[Path(m.__file__).name]=actual['source_sha']
    for p in (Path(__file__).parent/'d12xar_math').glob('d12s_integer_plan_*.py'):
        sources['d12xar_math/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(sources)==5
    return dict(route='semantic_rank_verification',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources=sources,results=PIN,match=True,scope='finite grammar only; not a model score')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    folder=a.out.parent if a.out else Path(__file__).parent
    d=verify(folder)
    if a.out:
        with a.out.open('x') as f:json.dump(d,f,indent=2,sort_keys=True)
    else:print(json.dumps(d,sort_keys=True))
if __name__=='__main__':main()
