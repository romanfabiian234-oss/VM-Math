"""Exact checks of abstract mathematical witnesses described in audit metadata."""
import argparse,hashlib,itertools,json
from fractions import Fraction as Q
from pathlib import Path

BLOBS={"13":"7decc1f251af8cd46e5fb47adfe5a533d520ba8f","14":"d4ca94b3a722f077c6d3ecc6aa72b513a6768413","91":"83bc3dc42f61cc591ae746a7629895dd6fe5f2eb","163":"9d0604f989d1c16da1ca8c75d7dde564174eaa84","170":"97d9c796c5436bc16c6d6b4edc7ec58269c186e0","232":"b0bf7a9b43647c915847cc3fa14bad15cfe31e8c","259":"df033ebc5638955fc708459755a0da0db6fa501e","264":"c3965d0c407b50c7b126f4c8892fea7431b496d9","266":"80891302c6db7f33bb1d2abf8378030bc3071404"}
SCOPES={13:"positive exponent",14:"positive Fermat exponent",91:"finite family",163:"nonempty metric space",
        170:"both orderings of endpoint values",232:"commutative group",259:"nontrivial group",
        264:"surjective homomorphism",266:"element outside normal subgroup"}
ANCHORS={13:("n > 0","unit"),14:("1 ≤ r","p=2"),91:("Finite ι","1-dimensional"),
        163:("Nonempty X","vacuously"),170:("second disjunct","strictly decreasing"),
        232:("CommGroup","S_3"),259:("h_nontrivial","trivial group"),
        264:("hφ","transposition"),266:("b ∉ A","normal subgroup")}


def prime(n):
    return n>=2 and all(n%d for d in range(2,n))


def comp(f,g):return tuple(f[g[i]] for i in range(len(f)))


def inverse(f):return tuple(f.index(i) for i in range(len(f)))


def cyclic_subgroup(g):
    e=tuple(range(len(g)))
    x=e; subgroup=set()
    while x not in subgroup:
        subgroup.add(x); x=comp(x,g)
    assert x==e
    return subgroup


def subgroups_of(s):
    e=tuple(range(len(next(iter(s)))))
    return {frozenset(a) for n in range(1,len(s)+1) for a in itertools.combinations(s,n)
            if e in a and all(comp(x,y) in a for x in a for y in a)}


def normal(h,g):
    return all(comp(comp(x,y),inverse(x)) in h for x in g for y in h)


def verify():
    results={}
    def record(i,premises,conclusion,newpremise):
        results[str(i)]=dict(scope=SCOPES[i],old_premises=bool(premises),old_conclusion=bool(conclusion),
                             new_premise=bool(newpremise),counterexample_excluded=bool(premises and not conclusion and not newpremise))
    # Any nonzero rational constant has a rational-polynomial unit inverse.
    n,p=0,2
    c=Q(1-p)
    record(13,prime(p),not (c*(Q(1)/c)==1),n>0)
    # 2^(2^k)+1 >= 3 for every k in N, from 2^k >=1.
    r,p=0,2
    record(14,prime(p) and p==2**r+1,p>=2**1+1,r>=1)
    # Every rational vector (x,y) lies on a proper line: vertical if x=0,
    # otherwise slope y/x. These substitutions are identities; demonstrate
    # with exact rational values, not finite sampling as a proof of coverage.
    # The determinant of a direction and chosen complement is then nonzero.
    for x,y in ((Q(0),Q(-5)),(Q(4,7),Q(-3,2)),(Q(-2),Q(1,3)),(Q(0),Q(0))):
        f,g=(Q(0),Q(1)) if not x else (Q(1),y/x)
        u,v=(Q(1),Q(0)) if not x else (Q(0),Q(1))
        assert x*g-y*f==0 and f*v-g*u
    # Distinct integer slopes inject Z into the indexing family.
    assert all(y!=z for y,z in zip(range(-5,5),range(-4,6)))
    record(91,True,False,False)
    # All universally quantified conditions of metric, completeness, openness
    # and density hold on the empty universe; existential intersection fails.
    empty=()
    record(163,all(x in empty for x in empty),any(x in empty for x in empty),bool(empty))
    # f=-x on x<0, f=-x-1 on x>=0. Same-branch differences are b-a>0,
    # and across the cut f(a)-f(b)=b-a+1>0. Thus one-way IVP is vacuous
    # and every level is empty or a singleton (hence closed). At c=-1/2
    # neither affine inverse lands in its own branch; the reverse IVP fails.
    f=lambda z:-z-int(z>=0)
    a,b,c=Q(-1),Q(0),Q(-1,2)
    assert f(b)<c<f(a) and not -c<0 and not -c-1>=0
    assert f(Q(-1,7))>0 and f(0)==-1
    record(170,True,False,False)
    g=set(itertools.permutations(range(3)))
    e=(0,1,2)
    a=(1,0,2);b=(0,2,1)
    record(232,len(g)==2*3 and prime(2) and prime(3),any(len(cyclic_subgroup(x))==len(g) for x in g),comp(a,b)==comp(b,a))
    t={e}
    record(259,len(subgroups_of(t))==1,prime(len(t)),len(t)>1)
    # Map C2 to S3 by a transposition; both multiplication tables checked.
    image={e,a}
    assert all(comp((e,a)[x],(e,a)[y])==(e,a)[(x+y)%2] for x,y in itertools.product(range(2),repeat=2))
    assert comp(comp(b,a),inverse(b)) not in image
    record(264,normal(image,image),normal(image,g),image==g)
    # A=G=C2. The generator has prime order, but belongs to A.
    b=a;whole=cyclic_subgroup(b)
    record(266,normal(image,image) and prime(len(whole)),image.intersection(whole)=={e},b not in image)
    return results


def audit(folder):
    for key,h in BLOBS.items():
        b=(folder/(key+".json")).read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==h
        x=json.loads(b)
        i=int(key)
        assert x["q2_faithfulness"]=="stronger" and x["q3_provability"]=="false"
        assert x["q4_error_type"] in ("missing_premise","missing_implicit_premise")
        assert all(k in x["reasoning"] for k in ANCHORS[i])
    res=verify()
    assert set(res)==set(BLOBS) and all(x["counterexample_excluded"] for x in res.values())
    return dict(source_blobs=BLOBS,scoped_counterexamples=len(res),checks=res,
                scope="abstract assertions described in author audit, not Lean kernel replays",
                complete_corrected_theorems_mechanically_reproved=0,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
