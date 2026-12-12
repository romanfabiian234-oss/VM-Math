"""Can eight fixed queries attain distance 3 even with arbitrary signed inputs?
This is a necessary Boolean relaxation only. If it has a solution one cannot
claim an actual integer design. If it is empty, no integer realization exists.
"""
from itertools import combinations,combinations_with_replacement,product,permutations
from functools import lru_cache
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse,json,time
I=(0,1,2)
pairs=tuple(combinations(I,2))
cycle=((0,1),(1,2),(2,0))
def different(*words):return all((x^y).bit_count()>=3 for x,y in combinations(words,2))
def counts():
    opts=[(b,r,t)for b in range(6,9)for r in range(7)
          for t in range(max(0,r+b-8),min(r,2)+1)]
    for a in combinations_with_replacement(opts,3):
        if sum(r for b,r,t in a)not in (5,6):continue
        if any(a[i][1]+a[j][1]<3 for i,j in pairs):continue
        if any(a[i][2]>a[j][0]-6 for i,j in permutations(I,2)):continue
        if any(b+r-2*t<3 for b,r,t in a):continue
        yield a
@lru_cache(None)
def placements(triple):
    b,r,t=triple
    # 0=neither, 1=B only, 2=R only, 3=both. All assignments on eight slots.
    def build(rem,words):
        if len(words)==8:
            yield words;return
        for i,c in enumerate(rem):
            if c:
                left=list(rem);left[i]-=1
                yield from build(left,words+(i,))
    return tuple(build([8-b-r+t,b-t,r-t,t],()))
def profiles(count):
    # Row order arbitrary. Sort the eight rows lexicographically by the
    # three local (B,R) states to remove column permutations only.
    parts=[placements(x)for x in count]
    a=parts[0][0]
    assert tuple(sorted(a))==a
    for b in parts[1]:
        if any(a[m]==a[m+1] and b[m]>b[m+1]for m in range(7)):continue
        for c in parts[2]:
            if any(a[m]==a[m+1]and b[m]==b[m+1]and c[m]>c[m+1]for m in range(7)):continue
            B,R=[[sum((1<<j)for j,v in enumerate(row)if v&bit)for row in(a,b,c)]for bit in(1,2)]
            if different(*R):yield B,R
@lru_cache(None)
def directed(bi,rj):
    return tuple(x for x in range(256)if not(x&~bi)and not(rj&~x)
      and x.bit_count()>=3 and (bi^x).bit_count()>=3)
@lru_cache(None)
def blocks(bi,ri,bj,rj):
    # x=Pij,y=Pji. At i, Pij=x and Qij=Bi & y. At j vice versa.
    out=[]
    for x,y in product(directed(bi,rj),directed(bj,ri)):
        if x&y&(ri^rj):continue # mutual nonzero division => equal magnitudes
        if not different(bi,ri,x,bi&y)or not different(bj,rj,y,bj&x):continue
        out.append((x,y))
    return tuple(out)
def compatible(a,b,u):
    # block a ends at common denominator, b starts there.
    return different(a[1],a[0]&u,b[0],b[1]&u)
def transitive(x,y,z):
    # Three oriented two-edge blocks. If Xi divides Xj and Xj divides Xk
    # with nonzero divisors, then Xi nonzero divides Xk even when Xk=0.
    v=(*x,*y,*z)
    return not any(v[h]&v[(h+2)%6]&~v[(h+5)%6]or
        v[h+1]&v[(h+3)%6]&~v[(h+4)%6]for h in (0,2,4))
def run():
    st=Counter();examples=[];feasible=0
    for a in counts():
        st['count_triples']+=1
        for B,R in profiles(a):
            st['profiles']+=1
            aa,bb,cc=[blocks(B[i],R[i],B[j],R[j])for i,j in cycle]
            if not aa or not bb or not cc:continue
            st['all_edges_nonempty']+=1
            for x in aa:
                ylist=[y for y in bb if compatible(x,y,B[1])]
                if not ylist:continue
                zlist=[z for z in cc if compatible(z,x,B[0])]
                for y,z in product(ylist,zlist):
                    if not compatible(y,z,B[2]):continue
                    st['all_pairs']+=1
                    if not transitive(x,y,z):continue
                    feasible+=1
                    if len(examples)<8:examples.append(dict(B=B,R=R,P=[x,y,z]))
    return dict(counts=st,necessary_patterns=feasible,examples=examples)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    t=time.time();r=run();r.update(route='ordered-eight-necessary-cover',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),wall=time.time()-t)
    if a.out:
        with a.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)
    else:print(json.dumps(r))

