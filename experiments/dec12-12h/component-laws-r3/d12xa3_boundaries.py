"""Boundary controls for the component theorem. Authored algebra, no additional model data."""
import argparse,json
from pathlib import Path
from itertools import permutations
import d12xa3_components as C
A=C.A
assert C.P.H(Path(C.__file__))=='a40f01dc60c44fcfeb5ae8f39d5ffb99c96db5177e2974afbc3310da163b0bf0'
def example():
    x=(1,2,3);s=((1,2,1,1),(1,2,1,1),(2,1,1,1),(1,2,1,1))
    T=C.Structure(x,s)
    g=(0,0,0,0,1,3,4,5)
    goal,moves=T.transform(g)
    # Fix newest required ID 5 at t=6. Its unique old ID 4 is ineligible at latest free t=3.
    # Duplicate 3 at t=3; this frees t=5 to copy 4, after which t=6 can become 5.
    path=[g]
    for t,j in ((3,3),(5,4),(6,5)):
        b=list(path[-1]);b[t]=j;path.append(tuple(b))
    assert moves['free_right']>0 and T.components==1 and all(T.valid(w)for w in path)
    assert 4 not in T.options[3] and 4 in T.options[5] and 3 in T.options[3]
    assert T.transform(path[-1])[0]==goal
    x2=(1,2,3)
    s2=((1,0,3,4),(2,0,2,4),(2,2,2,4),(4,1,4,0),(4,0,0,4))
    U=C.Structure(x2,s2);G=list(A.Attachments(x2,s2).assignments())
    assert U.components==len(G)==len(C.bfs(G))==6
    assert set(g[6:9] for g in G)==set(permutations((3,4,5)))
    assert all(U.transform(g)[0]==g for g in G)
    assert len(set(U.transform(g,True)[0]for g in G))==1
    assert len(set(A.signature(3,(0,0,2,1,0),g)for g in G))==3
    # Superimposed arbitrary filters destroy pair reconfigurability: 3x3 even cycle.
    arbitrary=[g for g in G if all(g[6+j] in allowed for j,allowed in enumerate(((3,4),(4,5),(5,3))))]
    assert len(arbitrary)==2 and sum(i!=j for i,j in zip(*arbitrary))==3
    return dict(shift=dict(x=x,steps=s,path=path,canonical=goal,checks=moves),
      block=dict(x=x2,steps=s2,components=U.components,frozen=U.frozen,terminal_classes=3),
      outside_equality_scope=dict(filtered_graphs=arbitrary,minimum_changed_positions=3))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);a=p.parse_args()
    a.out.write_text(json.dumps(dict(route='free-slot, tight suffix and unsupported non-nested candidate controls',source_sha=C.P.H(Path(__file__)),**example()),sort_keys=True))
