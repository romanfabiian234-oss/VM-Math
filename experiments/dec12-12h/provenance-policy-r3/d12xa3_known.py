"""Finite audit of named 3-vs-5 transcript. Independent graph and class construction."""
import itertools,json,argparse,hashlib
from pathlib import Path
import d12xa3_policy as P
from d12xa3_opt import main_case

def check():
    # x=(a,b,c)=(1,1,2), z_i=(x_i+c)-c, answer u+v, u,v in {a,b,z_i}; z_i must occur.
    worlds=[]
    for i,u,v in itertools.product(range(2),(0,1,4),(0,1,4)):
        if 4 in (u,v):
            g=(i,2,3,2,u,v)
            weights=tuple(int((i if u==4 else u)==j)+int((i if v==4 else v)==j)for j in range(2))
            worlds.append((g,weights))
    t=P.Task((1,1,2),((1,0,2,3),(3,1,2,1),(1,0,1,2)))
    assert len(worlds)==10 and t.X==tuple(g for g,w in worlds)
    assert all((t.label[i]==t.label[j])==(w==z)for i,(_,w) in enumerate(worlds)for j,(_,z) in enumerate(worlds))
    qs=tuple((j,k) for j in (0,4,5) for k in ((0,1) if j==0 else (0,1,4)))
    def answer(i,q):
        return int(worlds[i][0][q[0]]==q[1])
    def done(group):
        return len(set(worlds[i][1] for i in group))<=1
    def possible(group,d):
        if done(group):return True
        if d<1:return False
        return any(all(possible([i for i in group if answer(i,q)==b],d-1) for b in (0,1)) for q in qs)
    whole=range(len(worlds))
    assert not possible(whole,2) and possible(whole,3)
    def enough(fixed):
        return all(worlds[i][1]==worlds[j][1] or any(answer(i,q)!=answer(j,q)for q in fixed) for i,j in itertools.combinations(whole,2))
    counts=[sum(enough(f) for f in itertools.combinations(qs,d)) for d in range(9)]
    assert counts[:5]==[0]*5 and counts[5]>0
    checks=[]
    for i,(g,w) in enumerate(worlds):
        j=1-answer(i,(0,1))
        result=(1,1) if answer(i,(4,j)) or answer(i,(5,j)) else (2*j,2*(1-j))
        assert w==result
        checks.append([g,w])
    for cost in (1,2):
        a=main_case(t,cost)
        assert (a['worst'],a['fixed'],a['total'])==(3,5,28)
    assert main_case(t,1,graph=True)['worst']==4
    for x,r in [((1,1,1),((1,3,1,1),)),((1,1,1),((1,0,2,3),)),((1,1,1),((1,2,1,1),)*4)]:
        try:P.Task(x,r)
        except ValueError:pass
        else:raise AssertionError('domain or count limit')
    return dict(worlds=checks,fixed_set_counts=counts,minimum_fixed=5,minimum_binary_depth=3,minimum_expected_graph_uniform='14/5',malformed_scope_refusals=3)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    a.out.write_text(json.dumps(dict(route='manual named-case exhaustive reference proof',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**check()),sort_keys=True,indent=1))
