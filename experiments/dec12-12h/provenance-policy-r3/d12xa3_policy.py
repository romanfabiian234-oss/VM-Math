"""One unit cost, truthful binary questions about specific sources of specific operands.
No prose, annotation teacher, or numeric probes at inference. Possible arithmetic DAGs only."""
import argparse,sys,hashlib,json,datetime
from functools import lru_cache
from pathlib import Path
from itertools import combinations
SHA='843f2e807572db0188e1ad85ada85d8f8f61280a02f7a6686646106840a52258'
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parent
PUB=ROOT/'d12xa3_public'
assert H(PUB/'d12xar_attachment_core.py')==SHA
sys.path.insert(0,str(PUB))
import d12xar_attachment_core as A
assert Path(A.__file__).resolve()==PUB/'d12xar_attachment_core.py'
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()

class Task:
    def __init__(self,x,steps):
        s=A.Attachments(x,steps)
        if not 1<=s.count<=64 or 3 in s.ops:raise ValueError("empty, >64 worlds, or division")
        self.task=s
        self.X=tuple(s.assignments())
        self.all=(1<<s.count)-1
        self.n=len(x)
        self.label=tuple(A.signature(self.n,s.ops,g) for g in self.X)
        self.size=len(set(self.label))
        groups={}
        for i,k in enumerate(self.label):
            groups[k]=groups.get(k,0)|(1<<i)
        self.peers=tuple(groups[k] for k in self.label)
        self.Q={(t,j):sum((g[t]==j)<<i for i,g in enumerate(self.X)) for t,opts in enumerate(s.possible) for j in opts if len(opts)>1}
    def pool(self,scope='both'):
        if scope not in ('physical','register','both'):raise ValueError('scope')
        return {q:u for q,u in self.Q.items() if scope=='both' or (q[1]<self.n)==(scope=='physical')}
    def solved(self,b,graph=False):
        assert b
        return not b&(b-1) if graph else b&self.peers[(b&-b).bit_length()-1]==b
    def split(self,b,pool):
        seen=set()
        for q,u in pool.items():
            a=b&u;c=b^a
            if a and c and min(a,c) not in seen:
                seen.add(min(a,c))
                yield q,a,c
    def policy(self,scope='both',graph=False):
        pool=self.pool(scope)
        @lru_cache(None)
        def opt(b):
            if self.solved(b,graph):return 0,None
            return min(((1+max(opt(a)[0],opt(c)[0]),q) for q,a,c in self.split(b,pool)),default=(float('inf'),None))
        val,q=opt(self.all)
        if q is None and val:return None
        if val==float('inf'):return None
        def tree(b):
            cost,key=opt(b)
            if key is None:
                assert self.solved(b,graph)
                return [b]
            left=b&pool[key];right=b^left
            return [list(key),tree(left),tree(right)]
        return {'depth':val,'tree':tree(self.all)}
    def fixed(self,scope='both',graph=False):
        pool=self.pool(scope)
        required=set();parts=list(self.split(self.all,pool))
        for i,g in enumerate(self.X):
            for j in range(i):
                if graph or self.label[i]!=self.label[j]:
                    required.add(sum(1<<k for k,(_,a,c) in enumerate(parts) if ((a>>i)^(a>>j))&1))
        if 0 in required:return None
        for size in range(len(parts)+1):
            for J in combinations(range(len(parts)),size):
                v=sum(1<<j for j in J)
                if all(v&u for u in required):return [parts[j][0] for j in J]
        raise AssertionError('unsplit')
    def summary(self):
        return dict(x=self.task.x,steps=self.task.steps,graphs=len(self.X),polynomials=self.size,
                    physical=self.policy('physical'),register=self.policy('register'),both=self.policy(),
                    identify_graph=self.policy(graph=True),fixed=self.fixed())

def main():
    start=now()
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    tasks=[Task((2,2,4),((2,0,2,4),(4,1,4,0))),
           Task((2,2,4),((2,0,2,4),(2,2,2,4),(4,1,4,0))),
           Task((2,2,4),((2,0,2,4),(4,0,4,8))),
           Task((1,2,3),((1,0,2,3),(3,1,3,0)))]
    out=[t.summary() for t in tasks]
    assert [r['graphs'] for r in out]==[12,32,12,3]
    assert out[1]['physical'] is None and out[1]['register'] is None
    assert all(r['both']['depth']<=len(r['fixed']) and r['both']['depth']<=r['identify_graph']['depth'] for r in out)
    a.out.write_text(json.dumps(dict(route='fresh synthetic reachability, exact binary minimax',source_sha=H(Path(__file__)),core=SHA,begin=start,end=now(),cases=out),sort_keys=True))
if __name__=='__main__':main()
