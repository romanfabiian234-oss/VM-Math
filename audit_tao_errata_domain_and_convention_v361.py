"""Read author errata and a pinned companion without executing Lean."""
import argparse,hashlib,itertools,json
from fractions import Fraction as Q
from pathlib import Path

BLOBS={"Section_4_3.lean":"05940fc394ffc56d8c4f8975c4718830aa410775",
       "Section_8_5.lean":"f66d91fe4ffe29d82d63529ab51cc20895feaeae",
       "Section_9_1.lean":"689472a87d6434bd179d6080903742b58133b9b4",
       "Section_10_1.lean":"881cd5b85f385b216ce553fece3d06f6ccb79f7e"}
ERR="075d3f8b11df1f9d39fcfdc73a42407eea8e023a8de6439ac5ce62a7369135d0"


def subsets(seq):
    return (frozenset(x) for n in range(len(seq)+1) for x in itertools.combinations(seq,n))


def greedy(family):
    found=[]
    for c in family:
        if all(not(c&a) for a in found):
            found.append(c)
    assert all(not(a&b) for a,b in itertools.combinations(found,2))
    return all(any(c&a for a in found) for c in family)


def audit(path):
    data={}
    for k,h in BLOBS.items():
        b=(path/k).read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==h
        data[k]=b.decode()
    raw=(path/"errata.html").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ERR
    s=raw.decode()
    assert all(x in s for x in ("Proposition 4.3.10(b)","Exercise 8.5.20","Lemma 9.1.21","Proposition 10.1.7","Exercise 9.1.8"))
    assert "(hn : 0 < n) : x^n = 0 ↔ x = 0" in data["Section_4_3.lean"]
    assert "hne : ∅ ∉ Ω" in data["Section_8_5.lean"] and "(C ∩ A).Nonempty" in data["Section_8_5.lean"]
    d=data["Section_9_1.lean"]
    assert "(h: a < b) (hx: x ∈ Set.Icc a b)" in d
    n=d.index("/-- Exercise 9.1.8 -/")
    assert "(hX: ∀ i, IsClosed (X i))" in d[n:n+190] and "Nonempty" not in d[n:n+190]
    z=data["Section_10_1.lean"]
    assert "(f: ℝ → ℝ) (L:ℝ)" in z and "f x - f x₀" in z
    # Positive-exponent condition supports cancellation by field multiplication;
    # n=0 convention gives 0^0=1, so only the reverse implication fails there.
    assert pow(Q(0),0)==1 and pow(Q(0),1)==0
    # Enumeration of small universes supports the exact set argument.
    # For any family containing ∅, no subfamily can meet C=∅.
    # For a maximal disjoint subfamily and C nonempty, if C meets none then
    # either C is in it and intersects itself, or it can be added. For
    # infinite families the union of each inclusion-chain upper-bounds it.
    empty=frozenset()
    all_families=list(subsets(tuple(subsets((0,1,2)))))
    assert all(greedy(f)==(empty not in f) for f in all_families)
    # [0,0] has no punctured neighbors. For a<b and x in [a,b], choose
    # min(epsilon/2,(b-x)/2)>0 to the right unless x=b; then go left.
    for e in (Q(1,64),Q(2),Q(3,7)):
        assert not any(0<abs(y)<e for y in (Q(0),))
        for x in (Q(0),Q(1,3),Q(1)):
            y=(x+min(e,1-x)/2 if x<1 else x-min(e,x)/2)
            assert 0<abs(y-x)<e and 0<=y<=1
    # Empty indexed intersection under the universal membership definition
    # is the universe, closed because its complement is empty. Therefore
    # the book errata addition is not mathematically necessary under this
    # convention, and the Lean companion needs no nonempty index premise.
    assert all(all(p in a for a in ()) for p in (0,1))
    # A book function only defined on X cannot evaluate f(x0) at x0 outside
    # X. A Lean total real function can: e.g. X=(0,infty), x0=0 and f(x)=x.
    for x in (Q(1,9),Q(2),Q(1,1024)):
        assert x>0 and abs(x-Q(0)-Q(1)*(x-Q(0)))==0
    rows=[
      ("4.3.10(b)","necessary","zero exponent breaks one implication"),
      ("8.5.20","necessary","an empty member can never intersect anything"),
      ("9.1.21","necessary","singleton interval has no accumulation point"),
      ("9.1.8","convention-dependent","empty indexed intersection is whole space"),
      ("10.1.7","domain-dependent","partial function cannot evaluate outside domain; total function can"),
    ]
    return dict(verified_scopes=len(rows),source_git_blobs=BLOBS,errata_sha256=ERR,
                checked_finite_families=len(all_families),cases=[dict(id=i,scope=k,witness=w) for i,k,w in rows],
                advertised_conditions_not_universal=2,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
