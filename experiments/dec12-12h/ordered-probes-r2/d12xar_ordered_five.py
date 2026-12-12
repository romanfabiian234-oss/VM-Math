"""Five-symbol certificate on the nine fixed positive probes.
Four colors encode defined integers pointwise; code 4 denotes arithmetic
undefinedness, not the integer four. A missing transmission is None.
"""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
from hashlib import sha256
import argparse,json
import d12xar_ordered_code as C
COLORS={
    -572:0, -528:1, -426:3, -384:0, -360:1, -216:0, -204:1, -180:1, -144:2,
    -94:2, -88:1, -56:1, -48:3, -45:0, -44:0, -42:1, -40:1, -36:0,
    -34:1, -32:0, -30:0, -26:0, -22:1, -18:0, -16:2, -12:0, -10:2,
    -9:2, -8:0, -6:3, -4:3, -3:2, 0:2, 1:0, 2:0, 3:1,
    4:2, 6:2, 8:1, 9:1, 10:0, 12:3, 14:3, 15:3, 16:1,
    18:3, 22:0, 24:1, 26:3, 30:0, 32:3, 34:0, 36:2, 38:2,
    40:1, 42:0, 44:3, 45:0, 48:2, 51:0, 52:0, 54:1, 56:2,
    64:0, 72:1, 88:0, 94:2, 96:1, 98:2, 104:1, 108:3, 144:0,
    180:2, 192:1, 204:3, 216:0, 228:0, 240:3, 288:2, 360:0, 384:0,
    426:0, 438:0, 504:1, 528:0, 572:0, 580:0, 624:0, 648:0, 768:0,
    2304:3, 2592:0,
}
def encode(v):
    if v is None:return None
    if type(v)is str and v==C.U:return 4
    if type(v)is not int:raise ValueError('signed integer, undefined, or missing')
    # Total extension outside the 92 possible clean values. Collisions can
    # hide corruption; receiving a valid word is not proof the source was clean.
    return COLORS.get(v,0)

@lru_cache(None)
def catalog():
    return tuple((g,tuple(map(encode,r)))for g,r in C.book())
def decode_symbols(word,errors=0):
    if type(word)is not tuple or len(word)!=9:raise ValueError('word shape')
    if any(x is not None and(type(x)is not int or not 0<=x<=4)for x in word):
        raise ValueError('five-symbol alphabet, or None for missing')
    if type(errors)is not int or not 0<=errors<=9:raise ValueError('budget')
    matches=tuple(g for g,r in catalog()if sum(x is not None and x!=y for x,y in zip(word,r))<=errors)
    return ('inconsistent'if not matches else'unique'if len(matches)==1 else'ambiguous'),matches

def verify():
    raw=C.book();code=catalog()
    assert len(COLORS)==92 and set(COLORS)=={y for _,r in raw for y in r if y!=C.U}
    assert set(COLORS.values())==set(range(4))and encode(4)!=encode(C.U)and encode(None)is None
    assert encode(10**800)==0
    hist=C.hist([v for g,v in code]);assert min(hist)==3
    # At one and the same probe, each pair in this clique is forced apart:
    # those two functions differ on exactly three raw probes in total.
    witnesses=[]
    for x,y in combinations((-9,1,9,15),2):
        a,b=next((i,j)for i,(g,v)in enumerate(raw)for j,(h,w)in enumerate(raw)
           if v[0]==x and w[0]==y and sum(r!=s for r,s in zip(v,w))==3)
        witnesses.append((x,y,raw[a][0][0],raw[b][0][0]))
        assert encode(x)!=encode(y)
    corrections=erasures=bad=0
    for g,r in code:
        assert decode_symbols(r)==('unique',(g,))
        for i in range(9):
            for v in range(5):
                if r[i]==v:continue
                z=r[:i]+(v,)+r[i+1:]
                assert decode_symbols(z,1)==('unique',(g,))
                corrections+=1
        for i,j in combinations(range(9),2):
            z=tuple(None if p in(i,j)else v for p,v in enumerate(r))
            assert decode_symbols(z)==('unique',(g,))
            erasures+=1
    assert corrections==erasures==2880
    for (g,r),(h,s)in combinations(code,2):
        diff=[j for j in range(9)if r[j]!=s[j]]
        if len(diff)!=3:continue
        i,j,k=diff
        z=tuple(s[t]if t in(i,j)else r[t]for t in range(9))
        assert decode_symbols(z,1)==('unique',(h,))
        one_erased=z[:i]+(None,)+z[i+1:]
        assert decode_symbols(one_erased,1)[0]=='ambiguous'
        bad+=1
    assert bad==hist[3]and len(decode_symbols((None,)*9)[1])==80
    invalid=[(encode,(False,)),(encode,('none',)),(encode,(1.,)),(decode_symbols,((5,)*9,)),
       (decode_symbols,((0,)*8,)),(decode_symbols,((1,)*9,True)),(decode_symbols,((False,)*9,))]
    for fn,args in invalid:
        try:fn(*args)
        except ValueError:pass
        else:raise AssertionError('invalid input')
    return dict(route='ordered-five-symbol',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency=sha256(Path(C.__file__).read_bytes()).hexdigest(),defined_colors=4,tight_at=C.POSITIVE[0],
        clique_witnesses=witnesses,hist=hist,corrections=corrections,erasures=erasures,
        mixed_counterexamples=bad,invalid_rejected=len(invalid))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    r=verify()
    if a.out:
        with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=1)
    else:print(json.dumps(r))

