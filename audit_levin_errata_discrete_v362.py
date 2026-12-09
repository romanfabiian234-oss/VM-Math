"""Independent discrete scope fixes: count exact solutions and validate existence."""
import argparse,hashlib,itertools,json,re
from collections import Counter
from fractions import Fraction as Q
from math import comb,perm,prod
from pathlib import Path
from subprocess import run

FILES={"discretebook-fall2015.pdf":"acedfe72eb831ad99af9dc7f4e2320dedaeda4c6b0433829e64293ae91695a1d",
       "dmoi2-tablet.pdf":"27e7902d608eda69d86fdb60e0bb639e0ddc54cf2f868ece6337f9efa903033a",
       "errata.pdf":"4e90b4346de13014418f7820b5e0fbe141be4afd4fae085237134f9542220f12"}


def extract(folder):
    d={}
    for name,h in FILES.items():
        p=folder/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        data=run(["pdftotext","-layout",str(p),"-"],check=True,capture_output=True,text=True).stdout
        d[name]=" ".join(data.replace("−","-").split())
    old,new,err=(d[k] for k in ("discretebook-fall2015.pdf","dmoi2-tablet.pdf","errata.pdf"))
    assert "11 vertices other than those around the mystery face" in old
    assert "11 vertices including those around the mystery face" in new
    assert "x, y, and z are all greater than -3" in new and re.search(r"x \+ y \+ z .{0,3}8 for which",new)
    assert "2172170" not in err and "2162160, not 2192190" in err and "greater than or equal to -3" in err
    assert "2192190" in new and "P(14, 6)" in new


def count(bound):
    upper=8-2*bound
    actual=sum(8-x-y>=bound for x in range(bound,upper+1) for y in range(bound,upper+1))
    assert actual==comb(8-3*bound+2,2)
    return actual


def graph():
    # Start with the spherical pentagonal prism embedding. Replace its
    # top pentagon by a three-triangle fan and one side quad with four
    # triangular faces around a new interior vertex. These are local
    # disk subdivisions, so the embedding remains spherical.
    roof=[(0,1,2),(0,2,3),(0,3,4)]
    base=[(9,8,7,6,5)]
    sides=[((i+1)%5,i,5+i,5+(i+1)%5) for i in range(5)]
    quad=sides.pop(0)
    faces=roof+base+sides+[(a,b,10) for a,b in zip(quad,quad[1:]+quad[:1])]
    directed=Counter((a,b) for f in faces for a,b in zip(f,f[1:]+f[:1]))
    assert all(n==1 and directed[b,a]==1 for (a,b),n in directed.items())
    edges={tuple(sorted(e)) for e in directed}
    v=set(range(11))
    assert len(v)-len(edges)+len(faces)==2
    assert Counter(map(len,faces))=={3:7,4:4,5:1}
    assert len(edges)==21
    # For a planar graph, 3-connectivity gives a convex 3-polytope graph by
    # Steinitz; uniqueness of the spherical embedding preserves these faces.
    cutchecks=0
    for k in range(3):
        for cut in itertools.combinations(v,k):
            u=v.difference(cut)
            seen={min(u)}
            while True:
                more={b for a,b in directed if a in seen and b in u}
                if more<=seen:break
                seen.update(more)
            assert seen==u
            cutchecks+=1
    return dict(vertices=len(v),edges=len(edges),faces=len(faces),lengths=dict(Counter(map(len,faces))),
                directed_edges_paired=True,vertex_cut_checks=cutchecks)


def audit(folder):
    extract(folder)
    # Two incidence identities: 2E = 37+n, V-E+12=2.
    # Old V=11+n yields n=-5 (impossible). Correct V=11 yields n=5.
    old=Q(37-2*(11+12-2),2-1)
    new=2*(11+12-2)-37
    assert old==-5 and new==5
    counts={"original_strict":count(-2),"corrected_weak":count(-3)}
    assert counts==dict(original_strict=120,corrected_weak=171)
    value=perm(14,6)
    assert value==prod(range(9,15))==comb(14,6)*perm(6,6)==2162160
    return dict(source_hashes=FILES,root_families=3,integer_solutions=counts,
                original_face_sides_forced=int(old),corrected_face_sides=new,
                realization=graph(),permutation_count=value,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
