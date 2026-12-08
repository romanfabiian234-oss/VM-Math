"""Static DMath arithmetic preflight. Author Python solutions are never executed."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

REV="149a7403619ac1bd6ed10f50694ad82699d5cc03"
SHA={"train":"8c18e591d4e81072107887c1297dcc5971757e548b7d79069e28f01ac85703d8",
     "test":"2e177f353de07ff3937b0eab2b5cf49d8675b806195622a2505e8aebc992a394"}
TOKEN=re.compile(r"(?<![\d./A-Za-z])[-+]?(?:\d+\s+\d+/\d+|\d+/\d+|\d+\.\d+|\d+)(?![\d/A-Za-z]|\.\d)")
ATOM=re.compile(r"[-+]?(?:\d+/\d+|\d+(?:\.\d+)?)")
OP={"[OP_ADD]":"ADD","[OP_SUB]":"SUB"}


def source(root,split):
    b=(root/f"{split}.json").read_bytes()
    if sha256(b).hexdigest()!=SHA[split]:raise ValueError("wrong author split bytes")
    d=json.loads(b)
    if len(d)!=(7943 if split=="train" else 2079):raise ValueError("wrong confirmed author count")
    return d


def norm(s):
    return unicodedata.normalize("NFKC",str(s)).replace("−","-").replace("⁄","/").replace("∕","/")


def num(s):
    items=s.strip().split()
    if len(items)==1:return Fraction(items[0])
    if len(items)!=2:raise ValueError("unknown amount")
    whole=int(items[0])
    return Fraction(whole)+(1 if not items[0].startswith("-") else -1)*Fraction(items[1])


def amount_mentions(text):
    return [(m[0],num(m[0])) for m in TOKEN.finditer(norm(text))]


def skeleton(text):
    s=TOKEN.sub(" <number> ",norm(text).casefold())
    return " ".join(re.findall(r"[a-z]+|<number>",s))


def expression(text,authored_fractions):
    # Interpret only one binary +/- over two atomic values, where an explicit
    # textual fraction can be emitted as a postfix quotient of two literals.
    tokens=norm(text).split()
    stack=[]
    for v in tokens:
        if ATOM.fullmatch(v):
            stack.append((num(v),"literal"));continue
        if len(stack)<2:return None
        b,a=stack.pop(),stack.pop()
        if v=="[OP_DIV]" and a[1]==b[1]=="literal" and b[0] and a[0]/b[0] in authored_fractions:
            stack.append((a[0]/b[0],"textual_fraction"));continue
        if v in OP and not stack and v==tokens[-1] and len(tokens)<=7:
            if any(z[1] not in ("literal","textual_fraction") for z in (a,b)):return None
            return OP[v],a[0],b[0]
        return None
    return None


def check(row):
    if row["category"].casefold()!="arithmetic calculation":return "not_arithmetic",None
    text=row["question_en"]
    try:
        mentions=amount_mentions(text)
        match=expression(row["solution_abst_en"],{v for s,v in mentions if "/" in s})
        if not match:return "not_one_explicit_add_or_sub",None
        op,a,b=match
        expr=(a+b if op=="ADD" else a-b)
        if expr!=num(norm(row["answer_en"])):return "not_exact_numeric_target",None
        if sorted((a,b))!=sorted(v for _,v in mentions) or a==b or min(a,b)<0:
            return "not_two_unique_visible_literals",None
    except (ValueError,ZeroDivisionError,TypeError):
        return "unsupported_literal_or_target",None
    variant="fraction" if any("/" in s for s,v in mentions) else "decimal" if any("." in s for s,v in mentions) else "integer"
    return "candidate",(op,variant)


def run(root):
    train=source(root,"train");test=source(root,"test")
    # Test answers/expressions are not inspected, only text for exact skeleton overlap.
    held={skeleton(x["question_en"]) for x in test.values()}
    reasons=Counter();groups=Counter();unique=Counter();seen=set();overlap=Counter()
    for v in train.values():
        outcome,c=check(v);reasons[outcome]+=1
        if c is None:continue
        mode=":".join(c);groups[mode]+=1
        frame=skeleton(v["question_en"])
        if frame in held:
            overlap[mode]+=1;continue
        if frame not in seen:
            unique[mode]+=1;seen.add(frame)
    return dict(revision=REV,source_sha256=SHA,counts={k:len(v) for k,v in (("train",train),("test",test))},
        train_screen=reasons,strict_lexical_candidates=groups,unique_after_test_skeleton=unique,
        excluded_exact_test_skeleton=overlap,author_test_labels_used=False,author_python_executed=False,
        role_units_verified=False,fit_performed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.sources),indent=2,sort_keys=True))
