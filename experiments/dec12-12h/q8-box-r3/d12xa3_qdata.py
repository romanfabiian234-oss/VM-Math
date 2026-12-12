"""Freeze the scope and independently round exact dyadic inputs before trials."""
import argparse,hashlib,json,platform
from fractions import Fraction
from pathlib import Path
import d12xa3_qbox as Q
import d12xa3_mdata as G
ORIGINAL='213f88313ccb9601edca823ecb5c95e673019b6e8a8dc2190f951c04859eb51d'
H=G.H
assert H(Path(G.__file__))=='3ffa940c40eab1416c28f9c9acf5b897aca9ce53fd1cdb552941a7e169475eb6'
assert H(Path(Q.X.__file__))=='e009756c797dd27c471a0c0747a45071641d9092a7aee5d690b4c7228cc5a3d4'
LOCK=dict(scope='Post hoc diagnostic only. All MA3 profiles/rows; no fitting or selection. Reuse already pinned exact input. No clipped rows allowed in this dataset.',
    data='Concatenate raw bytes in MA3 input order, dimension given by each row. Plain int8 offset by 128, step=1/32, round nearest ties even; reject endpoint bytes 0 and 255. Closed independent radius 1/64, conservative vs preimage.',
    performance='Five rotated warm passes, wall per cell32; one untimed cell pass per arm before timing. Precomputed resident bytes, same in-memory score fallback, original full dyadic matching, scalar exact mask through m10. Include parse+action+fallback, exclude file reads, generation and imports. Encode measured separately. No claim compression saves time.',
    quality='Nominal differs, exact box certifies, local+price sufficient, actual fallback counts, storage payload incl fallback. Keep grid and continuous; report rejection and all doubts. No adoption.')
def banker(y):
    a=Fraction(y)*32
    c=a.numerator//a.denominator
    h=a-c
    return 128+c+int(h>Fraction(1,2)or (h==Fraction(1,2)and c%2==1))
def run(inp,out):
    assert H(inp)==ORIGINAL
    payload=out.with_suffix('.bin')
    count=0
    with payload.open('xb')as f:
        for line in inp.read_bytes().splitlines():
            _,arg=G.frame(line)
            f.write(Q.encode(*arg));count+=1
    with payload.open('rb')as f:
        for line in inp.read_bytes().splitlines():
            _,(x,s,z)=G.frame(line)
            b=bytes(banker(y)for r in z for y in r)
            assert b==f.read(len(b))
            for v,q in zip((v for row in z for v in row),b):
                assert 0<q<255 and abs(v-(q-128)/32)<=1/64
        assert count==1152 and f.read(1)==b''
    return dict(route='Q8 exact material verification before use',source_sha=H(Path(__file__)),input_sha=ORIGINAL,box=H(Path(Q.__file__)),quantized=H(payload),bytes=payload.stat().st_size,rows=count,lock=LOCK,python=platform.python_version())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);p.add_argument('--input',type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.input or a.out.with_name('d12xa3-mdata.jsonl'),a.out),sort_keys=True,indent=1))
