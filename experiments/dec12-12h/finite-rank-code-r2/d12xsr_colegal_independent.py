"""Independent primitive-constraint reconstruction and exact certificate replay."""
import argparse,json,hashlib,itertools,collections,datetime
from pathlib import Path
from fractions import Fraction
import d12xar_colegal_proof as P
E=P.E
PINS={'d12xar_colegal_proof.py':'249ba15ee650b3882bc5f3547a2fdabaf973b4db00c3265c4d410241f24ebb79','d12xar_colegal_grid.py':'90c440d62b57ba5217250ab4e3f5bac1457681c5f004d7123e123c5f67afb35c','d12xar_orbit_code.py':'57a52c057d5ac7057e784987a210cfe9251667ecd6d0a911c495b659a5fcdc0a','d12xar_math/d12s_integer_plan_classes.py':'6c6aa408855bafe1b484ba3170b45369283080ce3db56bad147de2fed8656e2a','d12xar_math/d12s_integer_plan_extended.py':'be015a08418bc5d58ea29c423e15a0bb3fd293555732177676081e53df47110a'}
def atom_expr(tag,*i):return (tag,)+tuple(sorted(i))
def leaf(i):return ('leaf',i)
def atoms_from_plan(p):
    a,b,c,u,v=p
    if v==3:
        if u==3:return [(atom_expr('product',b,c),leaf(a))]
        return [(leaf(c),atom_expr(('sum','diff','product')[u],a,b))]
    if v==5:
        if u==3:return [(leaf(b),leaf(a)),(leaf(a),atom_expr('product',b,c))]
        return [(atom_expr(('sum','diff','product')[u],a,b),leaf(c))]
    return [(leaf(b),leaf(a))]if u==3 else[]
def expr_from_poly(poly):
    if len(poly)==1:
        mask,scale=poly[0];assert abs(scale)==1
        ids=[i for i in range(3)if mask>>i&1];assert mask in range(1,8)
        assert len(ids)in(1,2)
        return leaf(ids[0])if len(ids)==1 else atom_expr('product',*ids)
    assert len(poly)==2
    assert all(mask in(1,2,4)and abs(scale)==1 for mask,scale in poly)
    ids=[mask.bit_length()-1 for mask,scale in poly]
    return atom_expr('sum'if poly[0][1]==poly[1][1]else'diff',*ids)
def atoms_from_domain(d):
    if d[0]=='all_integers':assert len(d)==1;return[]
    if d[0]=='and':return [atom for sub in d[1]for atom in atoms_from_domain(sub)]
    tag,bottom,top=d;assert tag in('nonzero_monomial_divides_polynomial','nonzero_polynomial_divides_polynomial')
    den=expr_from_poly(((bottom,1),))if type(bottom)is int else expr_from_poly(bottom)
    return [(den,expr_from_poly(top))]
def vector(expr,order):
    z=[0,0,0];tag,*ids=expr
    if tag=='leaf':z[ids[0]]=1
    elif tag=='sum':
        for i in ids:z[i]=1
    elif tag=='diff':
        i,j=sorted(ids,key=order.index);z[j]=1;z[i]=-1
    else:raise ValueError('nonlinear expression deliberately not linearized')
    return tuple(z)
def minus(a,b,scale=1):return tuple(x-scale*y for x,y in zip(a,b,strict=True))
def primitive(atom,order):
    den,num=atom;a,b=den[0],num[0]
    if a=='leaf'and b=='product':return []
    if a=='product'and b=='leaf':
        assert num[1]not in den[1:]
        return [minus(vector(num,order),vector(leaf(i),order),2)+(0,)for i in den[1:]]
    if a==b=='leaf':
        assert den[1]!=num[1]
        return [minus(vector(num,order),vector(den,order),2)+(0,)]
    assert a in('leaf','sum','diff')and b in('leaf','sum','diff')
    return [minus(vector(num,order),vector(den,order))+(0,)]
def system(domains,i,j,order):
    low,mid,high=order
    u=lambda i:tuple(int(k==i)for k in range(3))
    base=[u(low)+(1,),minus(u(mid),u(low))+(1,),minus(u(high),u(mid))+(1,)]
    return base+[r for k in(i,j)for atom in atoms_from_domain(domains[k])for r in primitive(atom,order)]
def execute(p,x,rational=False):
    def op(a,b,k):
        if k==0:return a+b
        if k==1:return a-b
        if k==2:return a*b
        if not b:return None
        if rational:return Fraction(a,b)
        return a//b if a%b==0 else None
    i,j,k,u,v=p;mid=op(x[i],x[j],u)
    if mid is None:return None
    return op(mid,x[k],v)if v<4 else op(x[k],mid,1 if v==4 else 3)
def run(folder):
    start=datetime.datetime.now(datetime.timezone.utc).isoformat()
    for f,h in PINS.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    b=(folder/'d12xar-colegal-proof.json').read_bytes();assert hashlib.sha256(b).hexdigest()=='75c2e7c01e348c4a606cd17df19f1e265c06f73a48b901869346c0b53c6c702e';cert=json.loads(b)
    domains,programs=P.C.catalogue();members=collections.defaultdict(list);c=collections.Counter();rules=collections.Counter()
    for p in E.plans(3):
        d=E.domain_key(p)
        assert sorted(atoms_from_plan(p))==sorted(atoms_from_domain(d))
        members[domains.index(d)].append(p);c['trace_to_domain_reconstructions']+=1
    assert len(domains)==31 and len({E.key(p)for p in E.plans(3)})==80
    for d in domains:
        for atom in atoms_from_domain(d):rules[atom[0][0]+' divides '+atom[1][0]]+=1
    common={tuple(ij):tuple(x)for ij,x in cert['witnesses']};dual={tuple(ij):rows for ij,rows in cert['dual']}
    universe=set(itertools.combinations_with_replacement(range(31),2))
    assert len(common)==len(cert['witnesses'])==433 and len(dual)==len(cert['dual'])==63
    assert set(common).isdisjoint(dual)and set(common)|set(dual)==universe and cert['unknown']==[]
    for ij,x in common.items():
        assert len(x)==3 and all(type(n)is int and n>0 for n in x)and len(set(x))==3
        for i in set(ij):
            for p in members[i]:assert execute(p,x)is not None;c['witness_member_execution_replays']+=1
    for (i,j),multipliers in dual.items():
        assert len(multipliers)==6
        for order,weights in zip(itertools.permutations(range(3)),multipliers,strict=True):
            rows=system(domains,i,j,order)
            assert rows==P.rows(domains,i,j,order)
            assert len(rows)==len(weights)and all(type(w)is int and w>=0 for w in weights)
            summed=[sum(w*row[k]for w,row in zip(weights,rows,strict=True))for k in range(4)]
            assert summed[:3]==[0,0,0]and summed[3]>0
            c['independent_farkas_rows']+=1;c['farkas_positive_rhs_total']+=summed[3]
    # Supplemental implementation stress is not the symbolic soundness proof.
    for x in itertools.permutations(range(1,11),3):
        order=tuple(sorted(range(3),key=x.__getitem__))
        for i,d in enumerate(domains):
            expected=execute(programs[i],x)is not None
            assert expected==E.defined(d,x);c['domain_executor_checks']+=1
            if expected:
                for atom in atoms_from_domain(d):
                    for row in primitive(atom,order):assert sum(a*b for a,b in zip(row[:3],x,strict=True))>=row[3];c['necessary_inequality_checks']+=1
        for p in E.plans(3):
            assert (execute(p,x)is not None)==E.defined(E.domain_key(p),x);c['all_program_definedness_checks']+=1
    # Necessary assumptions and prohibited stronger inference have direct controls.
    assert execute((0,1,2,2,3),(2,3,6))==1
    assert 2%6 and 3%6
    assert execute((0,1,2,1,3),(2,2,3))==0
    assert execute((0,1,2,3,0),(0,2,3))==3
    examples=[]
    for a,b,x in [((0,1,2,3,2),(0,2,1,2,3),(1,2,4)),((0,1,2,3,5),(1,2,0,2,3),(2,3,4))]:
        assert execute(a,x)is None and execute(b,x)is not None
        assert execute(a,x,True)==execute(b,x,True)==execute(b,x)
        examples.append(dict(first=a,second=b,inputs=x,first_exact=None,second_exact=execute(b,x),both_rational=int(execute(b,x))))
    assert execute((0,1,2,1,1),(1,3,2))==-4
    return dict(route='independently_reconstructed_colegal_certificates',generation='r2',start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_pins=PINS,counts=dict(c,domains=31,full_functions=80,all_domain_pairs=496,common_pairs=433,incompatible_pairs=63,strict_orders_per_incompatible=6,max_witness=max(map(max,common.values())),primitive_rule_types=len(rules)),primitive_types=rules,rational_equal_but_one_undefined=examples,symbolic_justifications=['For distinct positive integers d,n with d dividing n, n=q*d and n!=d imply q>=2.','If a*b divides c, c>=a*b. Distinctness c!=a,c!=b strengthens each bound to c>=2*a,c>=2*b even when a or b is one.','A nonzero integer dividend exactly divisible by a nonzero divisor has absolute value at least the absolute divisor. Sum positivity and difference nonzero follow from positive distinct inputs.','A divisor of a product need not divide either factor; no such constraint is emitted.','The six strict integer orders partition exactly the declared input scope. Nonnegative multipliers yielding zero coefficients and positive RHS contradict every real solution to the necessary inequalities.','Execution-domain identities for nested division preserve both intermediate exactness and nonzero denominators; rational cancellation alone does not prove equality.'],limits=['Formal catalogue only; no language, model accuracy, or general arithmetic solver claim.','Strictly positive PAIRWISE DISTINCT input VALUES are essential, not merely distinct physical slots. Signed exact intermediates and outputs remain allowed.','If a future primitive shape is unsupported, this reconstruction raises rather than assuming feasibility or infeasibility.','A bound at least eighteen preserves all supplied common witnesses; smaller bounds are not certified by this dichotomy.','Finite stress supplements the exhaustive primitive-shape reasoning and exact certificate sums; finite absence is never an infeasibility proof.'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args();v=run(a.out.parent)
    with a.out.open('x')as f:json.dump(v,f,indent=2,sort_keys=True)
