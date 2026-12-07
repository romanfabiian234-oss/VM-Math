"""Strict sequential state tracking on the published BBH swapping tasks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import resource
import time
import numpy as np
from binding_pointer import ALPH,choose

NAME=r"[A-Z][a-z]{1,27}"
ASSIGN=re.compile(r"^("+NAME+r") (?:has|holds|is holding|is dancing with|is paired with|is reading|owns|starts with) (.+)$")
MOVE=re.compile(r"^(?:(?:First|Second|Then|Next|Finally|Afterwards|After that), )?("+NAME+r") and ("+NAME+r") (?:swap|trade|exchange)(?: their)? (?:balls|books|partners|items|gifts|presents|positions|objects|cards|pets|shirts|baskets|toys)$")
QUERY=re.compile(r"("+NAME+r") (?:has|holds|is holding|is dancing with|is paired with|is reading|owns|ends up with)(?: the| a| an|)?(?:\?|:)?$")
OPTION=re.compile(r"\(([A-G])\)\s+(.+)")
ASSIGN_PLUS=re.compile(ASSIGN.pattern.replace("(?:has|","(?:gets|has|"))
MOVE_PLUS=re.compile(MOVE.pattern.replace("(?:swap|","(?:switch|swap|"))
ASSIGN_SPORT=re.compile(ASSIGN_PLUS.pattern.replace("(?:gets|","(?:is playing|gets|"))
QUERY_SPORT=re.compile(QUERY.pattern.replace("(?:has|","(?:is playing|has|"))
SKIP=re.compile(r"^(?:as the |throughout the |during the |at various points|over the course of )",re.I)


def obj(s):
    w=re.sub(r"^(?:a|an|the) ","",s.strip().lower())
    w=re.sub(r" (?:ball|book|gift|present|card|partner)$","",w)
    if not re.fullmatch(r"[a-z0-9]+(?:[ -][a-z0-9]+){0,6}",w):
        raise ValueError("object_surface")
    return w


def parse(q,n,enhanced=False):
    if len(q)>5100 or q.count("Options:")!=1:
        raise ValueError("envelope")
    base,lines=q.split("Options:")
    opts=[]
    for line in lines.strip().splitlines():
        m=OPTION.fullmatch(line.strip())
        if m is None:raise ValueError("option_format")
        opts.append((m[1],obj(m[2])))
    if len(opts)!=n or len({x for _,x in opts})!=n or [k for k,_ in opts]!=list("ABCDEFG"[:n]):
        raise ValueError("option_shape")
    parts=[x.strip() for x in re.split(r"\.\s*|\n+",base) if x.strip()]
    if not parts:raise ValueError("body")
    start=None
    initial={}
    for i,s in enumerate(parts[:4]):
        if ":" not in s:continue
        prefix,list_=s.split(":",1)
        if not re.search(r"\b(?:start|initially|beginning)\b",prefix,re.I):continue
        entries=re.split(r",\s*(?:and\s+)?|\s+and\s+",list_.strip())
        m=[(ASSIGN_SPORT if enhanced>=2 else ASSIGN_PLUS if enhanced else ASSIGN).fullmatch(a) for a in entries]
        if len(m)!=n or any(i is None for i in m):raise ValueError("initial_bindings")
        initial={i[1]:obj(i[2]) for i in m}
        if len(initial)!=n or set(initial.values())!={x for _,x in opts}:
            raise ValueError("initial_inventory")
        start=i
        break
    if start is None:raise ValueError("initial_envelope")
    moves=[]
    for s in parts[start+1:-1]:
        m=(MOVE_PLUS if enhanced else MOVE).fullmatch(s)
        if m:
            a,b=m.groups()
            if a==b or a not in initial or b not in initial:raise ValueError("invalid_actor")
            moves.append((a,b))
            if len(moves)>20:raise ValueError("moves_bound")
        elif not moves and SKIP.match(s) and not any(re.search(r"\b"+re.escape(k)+r"\b",s) for k in initial):
            continue
        else:raise ValueError("transition_surface")
    if not moves:raise ValueError("no_moves")
    query=(QUERY_SPORT if enhanced>=2 else QUERY).search(parts[-1])
    if query is None or query[1] not in initial:
        raise ValueError("query_surface")
    return initial,moves,query[1],opts


def exact(values,moves):
    state=values.copy()
    for a,b in moves:
        state[a],state[b]=state[b],state[a]
    return state


def pointer(values,moves,ask,weights):
    if not weights[-4]>0:
        raise ValueError("uncertified_rank")
    code={k:ALPH[i] for i,k in enumerate(values)}
    keys=list(code.values());mem=list(values.values())
    def read(who):
        row=(keys,mem,len(keys),code[who],None)
        i=choose(row,weights,"mask")
        if i is None:raise ValueError("unbound")
        return mem[i]
    for a,b in moves:
        av,bv=read(a),read(b)
        keys.extend([code[a],code[b]])
        mem.extend([bv,av])
    return read(ask)


def run(data,weights_path,enhanced=False):
    start=time.process_time()
    with np.load(weights_path,allow_pickle=False) as z:w=z["s7_mask"]
    result={}
    for size,n in (("three",3),("five",5),("seven",7)):
        raw=(data/f"tracking_shuffled_objects_{size}_objects.json").read_bytes()
        if len(raw)>240_000:raise ValueError("file_bound")
        rows=json.loads(raw)["examples"]
        if len(rows)>300:raise ValueError("rows")
        c=Counter(n=len(rows))
        for example in rows:
            q=example["input"]
            try:
                initial,moves,ask,options=parse(q,n,enhanced)
                ground=exact(initial,moves)[ask]
                guess=pointer(initial,moves,ask,w)
                code={v:"("+key+")" for key,v in options}
                c["valid_text"]+=1
                c["pointer_reference_agree"]+=int(ground==guess)
                c["exact_right"]+=int(code[ground]==example["target"])
                c["pointer_right"]+=int(code[guess]==example["target"])
                c["initial_only_right"]+=int(code[initial[ask]]==example["target"])
            except ValueError as e:
                c["refused"]+=1
                c[str(e)]+=1
        result[size]={"counts":c,"sha256":hashlib.sha256(raw).hexdigest()}
    return {"panels":result,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.data,a.checkpoint),sort_keys=True,indent=2)+"\n")
