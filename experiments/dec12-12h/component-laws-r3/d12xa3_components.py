"""One-attachment reconfiguration, tight Hall suffixes, and feasible two-site transfers.
Only complete equal-value chronological candidate sets with unrestricted reuse."""
from collections import Counter,defaultdict
from itertools import combinations
from hashlib import sha256
from math import prod
from pathlib import Path
import json,argparse
import d12xa3_policy as P
A=P.A
assert P.H(Path(P.__file__))=='d9b45c0eb5f80f3987dc0f664f1e7fdbb882da6e010834494ed856e3e79211e5'
DIGEST={'labeled':'f3485d570f282f3d7afe0062ffc3d3a929ef38abd849ee3a3f91ef85f562fc57',
        'train':'2c2c6989825911d400ef78cd4147a837a03e7c77c750be03784e27f6c512455b',
        'held':'32f45638fe3a2b080f0928210331c6dc2707dad0d13da1a6c86ba16f6bdc8787'}

class Structure:
    def __init__(self,x,steps):
        self.n=n=len(x)
        self.options=o=A.choices(tuple(x),tuple(tuple(s) for s in steps))
        if not all(o):raise ValueError('empty source set')
        self.R=tuple(range(n,n+len(steps)-1))
        self.S=S={i:tuple(t for t,candidates in enumerate(o)if i in candidates) for i in self.R}
        self.groups=[]
        self.frozen=set();self.components=1;self.physical=set(x)
        for v in sorted({a for row in steps for a in row[::2]}|{row[-1]for row in steps[:-1]}):
            r=[i for i in self.R if steps[i-n][-1]==v]
            slots=[t for t in range(len(o))if steps[t//2][2*(t%2)]==v]
            assert all(set(S[i])>=set(S[j])for i,j in combinations(r,2))
            slack=[len(S[i])-len(r)+k for k,i in enumerate(r)]
            if any(a<0 for a in slack):raise ValueError('Hall deficit')
            start=slack.index(0)if 0 in slack else len(r)
            frozen=set() if start==len(r)else set(S[r[start]])
            self.components*=prod(a+1 for a in slack[start:])
            self.frozen.update(frozen)
            self.groups.append((v,r[:start],sorted(set(slots)-frozen)))
        self.frozen=tuple(sorted(self.frozen))
    def valid(self,g):
        return len(g)==len(self.options) and all(j in opts for j,opts in zip(g,self.options)) and set(self.R)<=set(g)
    def component(self,g):return tuple(g[i] for i in self.frozen)
    def transform(self,g,swaps=False):
        if not self.valid(g):raise ValueError('invalid graph')
        a=list(g);moves=Counter()
        def change(t,j,reason):
            if a[t]!=j:
                a[t]=j;moves[reason]+=1
                assert self.valid(a)
        if swaps:
            open_slots=set(range(len(a)))
            for i in self.R:
                p=min(open_slots.intersection(self.S[i]))
                q=min(t for t in open_slots if a[t]==i)
                assert p<=q
                if p!=q:
                    a[p],a[q]=a[q],a[p];moves['swap']+=1
                    assert self.valid(a)
                open_slots.remove(p)
            for t in sorted(open_slots):change(t,self.options[t][0],'other')
            return tuple(a),moves
        for value,required,slots in self.groups:
            need=set(required);open_slots=set(slots)
            def free(t):
                return a[t]not in need or sum(a[u]==a[t] for u in open_slots)>1
            for i in reversed(required):
                p=min(open_slots.intersection(self.S[i]))
                if a[p]!=i and not free(p):
                    old=a[p]
                    while True:
                        f=max(t for t in open_slots if free(t))
                        if old in self.options[f]:
                            change(f,old,'absorb');break
                        q=min(t for t in open_slots if t>f and a[t] in self.options[f])
                        assert q!=p
                        change(f,a[q],'free_right')
                        assert free(q)
                change(p,i,'pin')
                need.remove(i);open_slots.remove(p)
            for t in sorted(open_slots):change(t,self.options[t][0],'other')
        assert self.component(g)==self.component(a)
        return tuple(a),moves

def bfs(G):
    V=set(G);groups=[]
    while V:
        first=min(V);todo=[first];V.remove(first);cell=[first]
        while todo:
            x=todo.pop()
            for y in list(V):
                if sum(a!=b for a,b in zip(x,y))==1:
                    todo.append(y);cell.append(y);V.remove(y)
        groups.append(cell)
    return groups

def checked(path,split):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST[split]
    for row in raw.splitlines():yield json.loads(row)

def small(path):
    c=Counter();hist=Counter();tally=Counter()
    for x,s,graphs,labels in checked(path,'labeled'):
        T=Structure(x,s);G=[tuple(g) for g in graphs]
        cells=bfs(G)
        assert len(cells)==T.components
        assert len({T.component(g)for g in G})==len(cells)
        assert all(len(set(T.component(g)for g in cell))==1 for cell in cells)
        canon=set();both=set()
        for g in G:
            a,m=T.transform(g);canon.add(a);tally.update(m)
            b,m=T.transform(g,True);both.add(b);tally.update(m)
        assert len(canon)==T.components and len(both)==1
        c['rows']+=1;c['graphs']+=len(G);hist[T.components]+=1
        c['any_frozen']+=int(bool(T.frozen))
        c['no_physical_value_group']+=int(any(v not in x for v,_,_ in T.groups))
        if T.components>1:
            c['disconnected']+=1
            lab={g:json.dumps(y) for g,y in zip(G,labels)}
            c['terminal_also_varies']+=int(len(set(lab.values()))>1)
            mixtures=[Counter(lab[g]for g in cell) for cell in cells]
            # Components have identical cardinality: all unfrozen assignments are independent of the frozen permutation.
            assert len(set(map(len,cells)))==1
            c['uniform_within_component_terminal_law_differs']+=int(any(z!=mixtures[0]for z in mixtures))
            # Stronger: same free choices, vary only the tight block.
            freq=defaultdict(set)
            for g in G:freq[tuple(z for j,z in enumerate(g)if j not in T.frozen)].add(lab[g])
            c['terminal_sensitive_at_fixed_free_choices']+=int(any(len(y)>1 for y in freq.values()))
    return dict(counts=c,histogram=hist,legal_moves=tally)

def check_chain(path,split):
    c=Counter()
    for seed,n,m,style,k,x,s,cues,labels in checked(path,split):
        T=Structure(x,s)
        pins=tuple(min(t for t in T.S[i] if t//2==i-n+1)for i in T.R)
        assert len(set(pins))==m-1 and T.components==1
        c['rows']+=1;c['tight_present']+=int(bool(T.frozen));c['frozen_positions']+=len(T.frozen)
        for mass,rank,g in labels:
            a=list(g);assert T.valid(a)
            for t,i in zip(pins,T.R):
                a[t]=i;assert T.valid(a)
            for j,opt in enumerate(T.options):
                if j not in pins:a[j]=opt[0];assert T.valid(a)
            T.transform(g)
            c['sampled_graph_paths_checked']+=1
    return c

def witness():
    x=(2,3,4);s=((2,0,2,4),(2,2,2,4),(4,1,4,0))
    T=Structure(x,s)
    G=list(A.Attachments(x,s).assignments())
    assert len(G)==T.components==len(bfs(G))==2
    assert len(set(T.transform(g,True)[0]for g in G))==1
    vals=[A.execute((3,3,4),(0,2,1),g)[0]for g in G]
    assert sorted(vals)==[-3,3]
    # Known missing-domain and no-physical controls.
    for e in (((2,0,2,4),(2,0,2,4)),((9,0,3,12),)):
        try:Structure(x,e)
        except ValueError:pass
        else:raise AssertionError('infeasible')
    return dict(x=x,steps=s,graphs=G,assignment_components=T.components,at_334=vals,infeasible_refusals=2)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int)
    for split in DIGEST:p.add_argument('--'+split,type=Path)
    a=p.parse_args()
    paths={k:getattr(a,k) or a.out.with_name(('d12xa3-material' if k=='labeled'else'd12xa3-cgdata')+'.'+k+'.jsonl') for k in DIGEST}
    report=dict(route='structural conditional-law connectivity, not refit or new counts from prose',source_sha=P.H(Path(__file__)),data=DIGEST,small=small(paths['labeled']),witness=witness(),**{k:check_chain(paths[k],k)for k in ('train','held')})
    a.out.write_text(json.dumps(report,sort_keys=True,indent=1))
