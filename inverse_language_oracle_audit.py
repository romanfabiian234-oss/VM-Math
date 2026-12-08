"""Offline key/provenance and frozen inverse-runtime audit.

Never import this module into candidate generation or inference. Coverage and
overlap checks apply to the already-fixed panel; they do not repair or select
held rows. Running the gold runtime is optional, and never changes eligibility.
"""
import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from operator import add, mul, sub, truediv
from pathlib import Path
import re
from time import perf_counter, process_time


OPS={ast.Add:add,ast.Sub:sub,ast.Mult:mul,ast.Div:truediv}
NUMBER=re.compile(r"(?<![A-Za-z_])(?:[0-9]+(?:\.[0-9]+)?(?:\s*/\s*[0-9]+)?)(?![A-Za-z_])")
WORDS=re.compile(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                 r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
                 r"sixty|seventy|eighty|ninety|hundred|thousand|half|quarter|third|dozen)\b",re.I)
TOK=re.compile(r"[a-z]+|[0-9]+(?:\.[0-9]+)?|[^\w\s]")


def digest(data):
    return sha256(json.dumps(data,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _require(ok, error):
    if not ok:
        raise ValueError(error)


def _trees(text):
    _require(isinstance(text,str) and text.isascii() and len(text)<=660 and text.count("=")==1,
             "equation_bound")
    sides=text.split("=")
    _require(all(len(s)<=330 and s.strip() for s in sides),"equation_bound")
    try:
        trees=[ast.parse(s.strip(),mode="eval").body for s in sides]
    except SyntaxError as e:
        raise ValueError("syntax") from e
    count=0
    for tree,side in zip(trees,sides,strict=True):
        for node in ast.walk(tree):
            if isinstance(node,ast.Constant):
                _require(type(node.value) is int and 0<=node.value<=30,"literal_out_of_scope")
                seg=ast.get_source_segment(side.strip(),node)
                _require(seg==str(node.value),"noncanonical_literal")
            elif isinstance(node,ast.Name):
                _require(node.id=="x","unknown_variable")
                count+=1
            elif isinstance(node,ast.BinOp):
                _require(type(node.op) in OPS,"unknown_operator")
            else:
                _require(isinstance(node,tuple(OPS)+(ast.Load,)),"unsupported_syntax")
    _require(count==1,"expected_exactly_one_x")
    return trees


def _sum(a,b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def _prod(a,b):
    _require(not (a[0] and b[0]),"nonlinear_source")
    return a[0]*b[1]+a[1]*b[0],a[1]*b[1]


def _form(t):
    """Return affine numerator and denominator; original domain checked separately."""
    if isinstance(t,ast.Name):return (Q(1),Q(0)),(Q(0),Q(1))
    if isinstance(t,ast.Constant):return (Q(0),Q(t.value)),(Q(0),Q(1))
    a,b=_form(t.left)
    c,d=_form(t.right)
    op=type(t.op)
    if op is ast.Add:return _sum(_prod(a,d),_prod(b,c)),_prod(b,d)
    if op is ast.Sub:return _sum(_prod(a,d),tuple(-x for x in _prod(b,c))),_prod(b,d)
    if op is ast.Mult:return _prod(a,c),_prod(b,d)
    if c==(0,0):raise ZeroDivisionError("identically_zero_divisor")
    return _prod(a,d),_prod(b,c)


def _eval(t,x):
    if isinstance(t,ast.Name):return x
    if isinstance(t,ast.Constant):return Q(t.value)
    return OPS[type(t.op)](_eval(t.left,x),_eval(t.right,x))


def exact_equation(equation):
    """Offline exact one-x result: unique, none, infinite, undefined, unsupported."""
    try:
        l,r=_trees(equation)
        (a,b),(c,d)=_form(l),_form(r)
        slope,shift=_sum(_prod(a,d),tuple(-x for x in _prod(b,c)))
        if not slope:
            return ("none" if shift else "infinite"),None
        x=-shift/slope
        try:
            good=_eval(l,x)==_eval(r,x)
        except ZeroDivisionError:
            return "none",None
        return ("unique",x) if good else ("none",None)
    except ZeroDivisionError:
        return "undefined",None
    except (ValueError,RecursionError):
        return "unsupported",None


def answer_bits(x):
    return max(abs(x.numerator).bit_length(),x.denominator.bit_length())


def exact_width(equation,x):
    """Peak reduced register width for both parsed trees including replay."""
    peak=0
    def walk(t):
        nonlocal peak
        if isinstance(t,ast.Name):q=x
        elif isinstance(t,ast.Constant):q=Q(t.value)
        else:q=OPS[type(t.op)](walk(t.left),walk(t.right))
        peak=max(peak,answer_bits(q))
        return q
    for t in _trees(equation):walk(t)
    return peak


def text_key(text,*,mask=False):
    s=text.casefold()
    if mask:
        s=NUMBER.sub(" qqqnum ",s)
        s=WORDS.sub(" qqqnum ",s)
    return tuple(TOK.findall(s))


def _shingles(k):
    return {k[i:i+4] for i in range(max(0,len(k)-3))}


def overlaps(rows):
    """Find cross-split exact, quantity-mask exact, and masked four-gram matches.

    Near match is a reporting diagnostic only. It does not prove a paraphrase,
    and zero matches do not rule out leakage of story logic or generation code.
    """
    exact=defaultdict(list)
    masks=defaultdict(list)
    candidate=defaultdict(list)
    near=[];counts=Counter()
    for split,ident,text in rows:
        key=text_key(text); mk=text_key(text,mask=True); gs=_shingles(mk)
        exact[key].append((split,ident)); masks[mk].append((split,ident))
        hits=Counter()
        for g in gs:
            hits.update(candidate[g])
        for (s,i,size),k in hits.items():
            if s!=split and k>=4 and 5*k>=4*(size+len(gs)-k):
                tag=":".join(sorted((s,split))); counts[tag]+=1
                if len(near)<100:near.append((s,i,split,ident))
        for g in gs:
            candidate[g].append((split,ident,len(gs)))
    def groups(d):
        g=[v for v in d.values() if len({s for s,_ in v})>1]
        return dict(groups=len(g),examples=g[:100])
    return dict(exact=groups(exact),number_mask=groups(masks),near_mask_fourgram=dict(counts=counts,examples=near))


def _value(s):
    _require(type(s) in (str,int),"answer must be a bounded exact literal")
    _require(len(str(s))<=80,"answer literal bound")
    return Q(s)


def verify_dataset(data,*,width=24):
    """Return pre-scoring integrity evidence for a mapping of named split → rows."""
    _require(type(width) is int and width in (24,30),"unsupported verification width")
    _require(isinstance(data,dict) and bool(data) and len(data)<=12,"invalid dataset splits")
    seen=set(); rows=[]; issues=[]; details=[]; families=defaultdict(Counter); parents=defaultdict(set)
    _require(sum(len(v) for v in data.values())<=15000,"too many audit rows")
    for split, subjects in data.items():
        _require(isinstance(split,str) and isinstance(subjects,list),"invalid split container")
        for d in subjects:
            _require(isinstance(d,dict) and {"id","parent","family","text","roles","equation","answer","status","reason"}<=d.keys(),
                     "incorrect row schema")
            ident,parent,family,text=(d[k] for k in ("id","parent","family","text"))
            _require(all(isinstance(x,str) and bool(x) for x in (ident,parent,family,text))
                     and len(text)<=4000 and ident not in seen,"duplicate or invalid row")
            seen.add(ident); rows.append((split,ident,text)); parents[parent].add(split)
            families[split][family]+=1
            notes=[]; verified=None; span_ambiguous=[]; peak=None
            status=d["status"]
            if status=="unique":
                if d["reason"] is not None:notes.append("positive_has_reason")
                if family not in ("rate_time","equal_output","parallel_rates"):notes.append("unexpected_positive_family")
                try:
                    claimed=_value(d["answer"])
                    r,x=exact_equation(d["equation"])
                    if r!="unique" or x!=claimed:notes.append("exact_answer_mismatch")
                    else:
                        verified=str(x)
                        peak=exact_width(d["equation"],x)
                        if peak>width:notes.append("trace_out_of_register_scope")
                except (ValueError, TypeError, ArithmeticError):
                    notes.append("invalid_declared_answer")
                roles=d["roles"]
                if not isinstance(roles,list) or len(roles)!=(2 if family=="rate_time" else 3):
                    notes.append("wrong_role_arity")
                else:
                    role_numbers=[]
                    for role in roles:
                        if not isinstance(role,str) or not role or role not in text:
                            notes.append("unattested_role")
                            continue
                        if text.count(role)>1:span_ambiguous.append(role)
                        z=NUMBER.findall(role)
                        if len(z)!=1:notes.append("role_without_one_visible_numeric_value")
                        else:
                            try:role_numbers.append(Q(z[0].replace(" ","")))
                            except (ArithmeticError,ValueError):notes.append("invalid_numeric_role")
                    if len(role_numbers)==len(roles):
                        try:
                            vals=[Q(t.value) for tree in _trees(d["equation"]) for t in ast.walk(tree)
                                  if isinstance(t,ast.Constant)]
                            if Counter(vals)!=Counter(role_numbers):notes.append("equation_literals_differ_from_roles")
                        except (ValueError,TypeError):
                            notes.append("unparseable_positive")
            elif status=="refused":
                if d["answer"] is not None or d["equation"] is not None or not isinstance(d["reason"],str) or not d["reason"]:
                    notes.append("invalid_control_label")
            else:notes.append("invalid_status")
            if notes:issues.append(dict(split=split,id=ident,issues=notes))
            details.append(dict(split=split,id=ident,exact_answer=verified,exact_register_peak=peak,
                                ambiguous_role_surface=span_ambiguous))
    leak_parents=sorted(k for k,v in parents.items() if len(v)>1)
    keys=overlaps(rows)
    return dict(ok=not issues and not leak_parents and not keys["exact"]["groups"],families=families,
                issue_count=len(issues),issues=issues,shared_parent_ids=leak_parents,overlap=keys,
                rows=len(rows),dataset_sha256=digest(data),details=details,
                caveat="answers and quantity-value multisets checked offline; no claim that wording entails a gold operation or control refusal without independent semantic review")


def load_frozen(policy,stack,seed=37,parser_seed=7):
    """Load only when explicitly requested after the panel was sealed."""
    from audit_dmath_integer_router import load_backend
    from experimental_neural_inverse import format_value,solve
    from portable_optimizer import public_model
    from train_four_op_register import Gate4
    from vm_inverse_policy import load_policy
    from vm_math_affine_neural_expression import parser_for
    path=Path(policy); stack=Path(stack)
    net,meta=load_policy(path)
    _require(meta.get("seed")==seed,"wrong frozen inverse checkpoint seed")
    ar_path=stack/f"neural-four-op-register-v1-{seed}-step380.npz"
    gate=Gate4().eval();gate.load_state_dict(public_model(ar_path)[0])
    backend=load_backend(stack,seed);routes=gate.compiled();syntax=parser_for(parser_seed)

    def execute(equation,width):
        r=solve(equation,syntax,net,backend,routes,width=width,verify=True)
        return dict(status=r["status"],answer=format_value(r["value"]),reason=r["reason"],
                    forward_verified=r["forward_verified"],calls=r["arithmetic_calls"])

    return execute,dict(policy=sha256(path.read_bytes()).hexdigest(),
                        alu_route=sha256(ar_path.read_bytes()).hexdigest(),
                        arithmetic_seed=seed,parser_seed=parser_seed,policy_metadata=meta)


def gold_runtime(data,execute,*,width=24,splits=None):
    """Run every predeclared positive form; report conditional ceiling, never prune failures."""
    _require(type(width) is int and width in (24,30),"unsupported runtime width")
    splits=tuple(data) if splits is None else tuple(splits)
    _require(bool(splits) and len(set(splits))==len(splits) and all(x in data for x in splits),"invalid run splits")
    rows=[]; counts=defaultdict(Counter);by_family=defaultdict(Counter)
    for split in splits:
        for d in data[split]:
            if d["status"]!="unique":continue
            r=execute(d["equation"],width)
            hit=r["status"]=="unique" and r["forward_verified"] and r["answer"] is not None and _value(r["answer"])==_value(d["answer"])
            v=Counter(rows=1,exact=int(hit),refused=int(r["status"]=="refused"),
                      wrong_accepted=int(r["status"]=="unique" and not hit))
            counts[split].update(v);by_family[f"{split}:{d['family']}"].update(v)
            rows.append(dict(split=split,id=d["id"],exact=hit,**r))
    return dict(counts=counts,by_family=by_family,details=rows,
                caveat="gold form is an oracle conditional on correct language grounding; no failed row is excluded")


def _equation_key(equation):
    def node(t):
        if isinstance(t,ast.Constant):return ("literal",t.value)
        if isinstance(t,ast.Name):return ("variable",)
        a,b=node(t.left),node(t.right)
        if type(t.op) in (ast.Add,ast.Mult):a,b=sorted((a,b))
        return (type(t.op).__name__,a,b)
    return tuple(sorted(node(t) for t in _trees(equation)))


def candidate_coverage(data,generate):
    """Measure strict slot+equation retrieval and control generation separately.

    Answer-equivalent but role-wrong candidates do not qualify. Negative
    controls may reach the arithmetic executor and are not automatically
    language-parser failures. This function never rewrites stored rows.
    """
    counts=defaultdict(Counter); rows=[]
    for split, ds in data.items():
        for d in ds:
            text=d["text"]; candidate=generate(text)
            choices=candidate["candidates"]; positive=d["status"]=="unique"; match=[]
            if positive:
                physical=set()
                for role in d["roles"]:
                    hits=list(NUMBER.finditer(role))
                    if len(hits)!=1 or text.count(role)!=1:break
                    i=text.index(role);a,b=hits[0].span();physical.add((i+a,i+b))
                if len(physical)==len(d["roles"]):
                    key=_equation_key(d["equation"])
                    spans=candidate["spans"]
                    for i,c in enumerate(choices):
                        if c["family"]!=d["family"]:continue
                        selected={(spans[j]["number_start"],spans[j]["number_end"]) for j in c["slots"].values()}
                        if selected==physical and _equation_key(c["equation"])==key:match.append(i)
            counts[split].update(rows=1,positive=int(positive),positive_with_exact_candidate=int(bool(match)),
                                 positive_with_multiple_exact=int(len(match)>1),controls=int(not positive),
                                 controls_admitted=int(not positive and candidate["status"]=="ok"))
            rows.append(dict(split=split,id=d["id"],status=candidate["status"],reason=candidate["reason"],
                             n_candidates=len(choices),exact_candidate_indices=match))
    return dict(counts=counts,details=rows)


def read_panel(path):
    raw=Path(path).read_bytes()
    _require(len(raw)<=12_000_000,"dataset exceeds audit budget")
    return json.loads(raw),sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",nargs=2,action="append",metavar=("NAME","PATH"),required=True,
                   help="JSON list of rows; repeat for named splits")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--width",choices=(24,30),default=24,type=int)
    p.add_argument("--policy",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--parser-seed",type=int,choices=(7,23,41),default=7)
    p.add_argument("--gold-split",action="append",help="run frozen math only on these named splits, default all")
    p.add_argument("--candidate-coverage",action="store_true",
                   help="record retrieval diagnostics without editing or filtering the frozen panel")
    p.add_argument("--out",type=Path)
    p.add_argument("--require-perfect-gold",action="store_true")
    a=p.parse_args();wall,cpu=perf_counter(),process_time();data={};hashes={}
    for name,path in a.split:
        _require(name not in data,"repeated split name")
        data[name],hashes[name]=read_panel(path)
    result=verify_dataset(data,width=a.width);result.update(input_hashes=hashes,width=a.width)
    if a.candidate_coverage:
        from vm_inverse_language_candidates import enumerate_candidates
        result["candidate_coverage"]=candidate_coverage(data,enumerate_candidates)
    if a.policy is not None:
        import torch
        torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
        run,provenance=load_frozen(a.policy,a.stack,a.seed,a.parser_seed)
        result.update(frozen=provenance,gold_runtime=gold_runtime(data,run,width=a.width,splits=a.gold_split))
    elif a.gold_split:
        p.error("--gold-split requires a frozen --policy")
    result.update(seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    s=json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open("x") as f:f.write(s)
    else:print(s,end="")
    if a.require_perfect_gold:
        groups=result.get("gold_runtime",{}).get("counts",{})
        if not groups or any(v.get("rows",0)!=v.get("exact",0) for v in groups.values()):
            raise ValueError("frozen arithmetic prefit gate failed; evidence retained")


if __name__=="__main__":
    main()
