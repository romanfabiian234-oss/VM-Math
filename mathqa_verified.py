"""Read published MathQA annotations without executing corpus strings; verify exact options."""
import argparse
import hashlib
import json
import math
import operator
import re
import resource
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

SOURCE_SHA="7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a"
FILES=("train.json","dev.json","test.json","challenge_test.json")
PROBLEM_NUM=re.compile(r"(?<![\w.])[-+]?(?:\d{1,12}(?:,\s*\d{3})*(?:\.\d{1,12})?|\.\d{1,12})(?![\w.])")
OPTION_VALUE=re.compile(r"[-+]?(?:\d{1,16}(?:,\d{3})*(?:\.\d{1,12})?|\.\d{1,12})(?:/[-+]?\d{1,12})?")
OPTION_LABEL=re.compile(r"(?:^|,)\s*([a-e])\s*\)\s*",re.I)
OP=re.compile(r"([a-z_]+)\(([^()]*)\)")
ARG=re.compile(r"(n|#)([0-9]{1,2})|const_([0-9]{1,8}(?:_[0-9]{1,8})?)")
ARITIES={k:v for v,ks in ((2,("add","subtract","multiply","divide","power","gcd","lcm","reminder","choose")),(1,("inverse","negate","floor","sqrt","factorial"))) for k in ks}


class Rejected(ValueError):
    pass


@dataclass(frozen=True)
class Approved:
    question:str
    family:str
    normalized:str
    formula:str
    gold:Q


def numbers(q):
    if not isinstance(q,str) or len(q)>2400:
        raise Rejected("question_bound")
    return [Q(re.sub(r"[,\s]","",m[0])) for m in PROBLEM_NUM.finditer(q)]


def numeric_choice(s):
    s=re.sub(r"\s+","",s)
    return Q(s.replace(",","")) if OPTION_VALUE.fullmatch(s) else None


def options(row):
    s=row["options"]
    key=row["correct"].lower().strip()
    matches=list(OPTION_LABEL.finditer(s))
    if [m[1].lower() for m in matches]!=list("abcde") or key not in "abcde" or len(key)!=1:
        raise Rejected("option_format")
    vals={m[1].lower():numeric_choice(s[m.end():matches[i+1].start() if i<4 else len(s)])
          for i,m in enumerate(matches)}
    gold=vals[key]
    if gold is None:
        raise Rejected("gold_not_plain_number")
    if any(v is None for v in vals.values()):
        raise Rejected("options_not_all_plain_numbers")
    if sum(v==gold for v in vals.values())!=1:
        raise Rejected("ambiguous_options")
    return gold


def integer(q,bound=4096):
    if q.denominator!=1 or abs(q)>bound:
        raise Rejected("limited_integer_domain")
    return int(q)


def operation(name,args):
    if name in ("add","subtract","multiply","divide","power"):
        if name=="power":
            return args[0]**integer(args[1],12)
        return {"add":operator.add,"subtract":operator.sub,"multiply":operator.mul,"divide":operator.truediv}[name](*args)
    if name=="inverse":
        return 1/args[0]
    if name=="negate":
        return -args[0]
    if name=="floor":
        return Q(math.floor(args[0]))
    if name=="sqrt":
        q=args[0]
        if q<0:
            raise Rejected("limited_sqrt_domain")
        a,b=math.isqrt(q.numerator),math.isqrt(q.denominator)
        if a*a!=q.numerator or b*b!=q.denominator:
            raise Rejected("limited_sqrt_domain")
        return Q(a,b)
    if name=="factorial":
        return Q(math.factorial(integer(args[0],24)))
    a,b=(integer(q,120 if name=="choose" else 4096) for q in args)
    if name=="gcd":return Q(math.gcd(a,b))
    if name=="lcm":return Q(math.lcm(a,b))
    if name=="reminder":return Q(a%b)
    if name=="choose":return Q(math.comb(a,b))
    raise AssertionError(name)


def compile_program(formula,nums):
    if not isinstance(formula,str) or not 1<=len(formula)<=650:
        raise Rejected("formula_bound")
    steps=formula.strip().rstrip("|").split("|")
    if not 1<=len(steps)<=14:
        raise Rejected("step_bound")
    values=[]
    code=[]
    for s in steps:
        m=OP.fullmatch(s.strip())
        if not m:
            raise Rejected("formula_syntax")
        name,raw=m.groups()
        if name not in ARITIES:
            raise Rejected("unsupported_operation")
        args=raw.split(",")
        if len(args)!=ARITIES[name]:
            raise Rejected("arity")
        gathered=[]
        tokens=[]
        for a in args:
            m=ARG.fullmatch(a.strip())
            if not m:
                raise Rejected("argument_syntax")
            tag,index,const=m.groups()
            if const is not None:
                gathered.append(Q(const.replace("_",".")))
                tokens.append(("C",const))
            else:
                idx=int(index)
                source=nums if tag=="n" else values
                if idx>=len(source):
                    raise Rejected("unbound_reference")
                gathered.append(source[idx])
                tokens.append((tag,idx))
        v=operation(name,gathered)
        if max(v.numerator.bit_length(),v.denominator.bit_length())>1024:
            raise Rejected("number_bound")
        values.append(v)
        code.append((name,tokens))
    need={len(code)-1}
    for i in range(len(code)-1,-1,-1):
        if i in need:
            need.update(j for tag,j in code[i][1] if tag=="#")
    if len(need)!=len(code):
        raise Rejected("dead_steps")
    return values[-1],code


def family(code):
    # Ignore concrete operand order among source numbers, but preserve dependency graph and reuse.
    ids={}
    result=[]
    for name,args in code:
        row=[]
        for tag,v in args:
            if tag=="n":
                row.append((tag,ids.setdefault(v,len(ids))))
            else:
                row.append((tag,0 if tag=="C" else v))
        result.append([name,row])
    return json.dumps(result,separators=(",",":"))


def verify(row):
    q=row["Problem"]
    gold=options(row)
    val,code=compile_program(row["linear_formula"],numbers(q))
    if val!=gold:
        raise Rejected("does_not_match_option")
    normalized=" ".join(PROBLEM_NUM.sub(" # ",q.lower()).split())
    return Approved(q,family(code),normalized,row["linear_formula"],gold)


def partition(template):
    bucket=int.from_bytes(hashlib.sha256(template.encode()).digest()[:4],"big")%10
    return "train" if bucket<7 else "dev" if bucket==7 else "test"


def ingest(path):
    b=path.read_bytes()
    if len(b)>10_000_000 or hashlib.sha256(b).hexdigest()!=SOURCE_SHA:
        raise ValueError("unchanged official archive required")
    with zipfile.ZipFile(path) as z:
        for name in FILES:
            if z.getinfo(name).file_size>27_000_000:
                raise ValueError("entry bound")
            rows=json.loads(z.read(name))
            yield name,rows


def structural_groups(approved):
    owned={}
    for file,a in approved:
        if file=="train.json":
            owned.setdefault(a.normalized,set()).add(a.family)
    usable={k:[] for k in ("train","dev","structural_test","official_test_unseen_family")}
    for file,a in approved:
        if file=="train.json" and len(owned[a.normalized])==1:
            k=partition(a.family)
            usable["structural_test" if k=="test" else k].append((file,a))
    seen_family={a.family for _,a in usable["train"]+usable["dev"]}
    for file,a in approved:
        if file=="test.json" and a.family not in seen_family and a.normalized not in owned:
            usable["official_test_unseen_family"].append((file,a))
    return usable,sum(len(v)>1 for v in owned.values())


def audit(path):
    started=time.process_time()
    originals={}
    all_ok=[]
    for file,rows in ingest(path):
        counts=Counter(total=len(rows))
        for row in rows:
            try:
                a=verify(row)
            except (Rejected,ArithmeticError,ValueError) as e:
                counts[str(e) if isinstance(e,Rejected) else type(e).__name__]+=1
                continue
            all_ok.append((file,a))
            counts["verified"]+=1
        originals[file]=counts
    pools,collisions=structural_groups(all_ok)
    part={k:{"n":len(v),"n_families":len({a.family for _,a in v}),
             "n_text_groups":len({a.normalized for _,a in v}),
             "by_original":Counter(file for file,_ in v)} for k,v in pools.items()}
    return {"source_sha256":SOURCE_SHA,"original":originals,"structural_split":part,
            "conflicting_masked_groups_in_official_train":collisions,
            "cpu_s":time.process_time()-started,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(audit(args.archive),indent=2)+"\n")
