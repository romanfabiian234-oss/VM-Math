"""Fixed public-text baseline for the shared typed unit-program inventory."""
import re

from audit_neural_unit_program_preflight import dimension_scoped_targets
from exact_units import U,spec
from neural_unit_program_contract import candidate_programs,identity,public_candidates


POLICY=dict(min_score=5.0,min_gap=1.0,explicit_unit_floor=6)
WORDS=re.compile(r"[A-Za-z]+",re.ASCII)
CLAUSE=re.compile(r"[!?;\n]|(?<!\d)\.|\.(?!\d)")
ALIASES={
    "dollar":"dollar dollars usd", "cent":"cent cents",
    "second":"second seconds sec secs", "minute":"minute minutes min mins",
    "hour":"hour hours hr hrs", "mile":"mile miles mi", "foot":"foot feet ft",
    "item":"item items unit units one ones piece pieces", "dozen":"dozen dozens",
    "percent":"percent percentage", "ratio":"ratio ratios",
}
FORM={f:u for u,forms in ALIASES.items() for f in forms.split()}
STOP=set("""a an and are at by can came did do does each for from had has have how in it many much
of on or per that the their them these they those to was were what which while who with would""".split())
UNRELATED=re.compile(r"\b(?:unrelated|separate|another customer|different balance|different order|"
                     r"not taken|never joined|did not join|did not count|not included|unused|idle timer|"
                     r"spare batch|other route|reference only|off the record)\b")
EARLIER=re.compile(r"\b(?:earlier|yesterday|previous|prior|old log)\b")
SAME=re.compile(r"\b(?:same|that run|that allocation|that stock|that balance|current|active|actual)\b")
START=re.compile(r"\b(?:opening|initially|originally|started|starting|at first|held|put aside|before)\b")
GAIN=re.compile(r"\b(?:add(?:ed|s)?|return(?:ed|s)?|credit(?:ed|s)?|replenish(?:ed|es)?|"
                r"increas(?:e|ed|es)|deposit(?:ed|s)?|receiv(?:e|ed|es)|more into)\b")
LOSS=re.compile(r"\b(?:remov(?:e|ed|es)|subtract(?:ed|s)?|took|tak(?:e|es|en)|"
                r"debit(?:ed|s)?|withdr(?:ew|awn)|spent|used up|gave away|left out)\b")
RATE=re.compile(r"\b(?:each|per|average|rate|pace|speed|for every)\b")
AGG=re.compile(r"\b(?:altogether|combined|total|in all|together|sum)\b")
REMAIN=re.compile(r"\b(?:after(?:ward|wards)?|new balance|remaining|left|change|still)\b")
DISTANCE_DIM=U["mile"][0]
DURATION_DIM=U["minute"][0]
COUNT_DIM=U["item"][0]


def _words(text):
    return WORDS.findall(text.casefold())


def _stem(w):
    if w.endswith("ies") and len(w)>4:
        return w[:-3]+"y"
    if w.endswith("s") and len(w)>3 and not w.endswith("ss"):
        return w[:-1]
    return w


def _clause(text,span):
    a,b=span
    lo=0;hi=len(text)
    for m in CLAUSE.finditer(text):
        if m.end()<=a:
            lo=m.end()
        elif m.start()>=b:
            hi=m.start();break
    return text[lo:hi].casefold()


def _dim(u):
    return spec(u)[0]


def _public_forms(text,candidates):
    f=dict(FORM)
    # A count noun written at a public item span is a label-free alias for
    # 'item' in this story, not a hidden global vocabulary.
    for z in candidates.values():
        a,b=z["span"]
        ws=_words(text[a:b])
        if ws and z["unit"] and z["unit"].split("/")[0] in ("item","dozen"):
            first=ws[1] if len(ws)>1 and ws[0] in ("dozen","dozens") else ws[0]
            if first not in f:
                f[first]=f[_stem(first)]="item"
    return f


def _unit_hints(query,forms):
    hints={}
    def hint(unit,n):
        hints[unit]=max(hints.get(unit,0),n)
    words=_words(query)
    for i,w in enumerate(words):
        if w not in forms:
            continue
        u=forms[w]
        hint(u,2)
        if i>0 and words[i-1] in ("in","into"):
            hint(u,8)
        if i>=2 and words[i-2:i] in (["how","many"],["how","much"]):
            hint(u,6)
        if i+2<len(words) and words[i+1] in ("per","each") and words[i+2] in forms:
            v=forms[words[i+2]]
            hint(f"{u}/{v}",10)
    duration=[forms[w] for w in words if w in forms and forms[w] in ("second","minute","hour")]
    for i,w in enumerate(words[:-1]):
        if w not in ("each","every") or not duration:
            continue
        denom=forms.get(words[i+1])
        if denom is not None and _dim(denom) in (DISTANCE_DIM,COUNT_DIM):
            hint(f"{duration[0]}/{denom}",10)
    for u in tuple(hints):
        if "/" in u:
            # Reject algebraically legal but surface-physically unlikely
            # self-rates only when the unit registry refuses them.
            spec(u)
    return hints


def _compatible(a,b,op,target):
    if a["quantity"] is None or b["quantity"] is None:
        return "missing_operand_unit"
    x,y=a["quantity"],b["quantity"]
    if op in "+-":
        if x.dim!=y.dim:
            return "operand_dimension"
        d=x.dim
    else:
        if op=="/" and y.value==0:
            return "zero_denominator"
        d=tuple(q+r if op=="*" else q-r for q,r in zip(x.dim,y.dim,strict=True))
    return None if d==_dim(target) else "target_dimension"


def score_row(row,target_units=None,*,programs=None):
    """Score a shared inventory; return rank scores and a fixed-rule abstention."""
    text,query=row["story"],row["query"]
    if not isinstance(query,str) or not 1<=len(query)<=600:
        raise ValueError("bounded unit query required")
    quantities=public_candidates(row)
    forms=_public_forms(text,quantities)
    hints=_unit_hints(query,forms)
    strongest=max(hints.values(),default=0)
    q=query.casefold()
    wanted={_stem(w) for w in _words(q) if w not in STOP and w not in forms}
    contexts={}
    for k,z in quantities.items():
        clause=_clause(text,z["span"])
        common=wanted&{_stem(w) for w in _words(clause) if w not in STOP and w not in forms}
        contexts[k]=dict(text=clause,unrelated=bool(UNRELATED.search(clause)),earlier=bool(EARLIER.search(clause)),
                         same=bool(SAME.search(clause)),start=bool(START.search(clause)),
                         gain=bool(GAIN.search(clause)),loss=bool(LOSS.search(clause)),
                         overlap=min(3.0,.75*len(common)))
    if programs is None:
        if target_units is None:
            target_units=dimension_scoped_targets(row,quantities)
        programs=candidate_programs(row,target_units)
    scores=[]; seen=set()
    for p in programs:
        z=identity(p)
        if z in seen:
            raise ValueError("duplicate canonical program")
        seen.add(z)
        if z is None:
            scores.append(dict(program=None,score=POLICY["min_score"],eligible=False,reason="explicit_abstention"))
            continue
        op,l,r,u=z
        if l not in quantities or r not in quantities:
            raise ValueError("unknown source span ID")
        program=dict(op=op,left_id=l,right_id=r,unit=u)
        a,b=quantities[l],quantities[r]
        x,y=contexts[l],contexts[r]
        why=_compatible(a,b,op,u)
        if why is None and strongest>=POLICY["explicit_unit_floor"] and hints.get(u,0)!=strongest:
            why="explicit_other_target_unit"
        if why is None and (x["unrelated"] or y["unrelated"]):
            why="explicitly_unrelated_source"
        if why is not None:
            scores.append(dict(program=program,score=None,eligible=False,reason=why))
            continue
        unit_score=hints.get(u,0)
        relevance=x["overlap"]+y["overlap"]+1.25*(x["same"]+y["same"])-1.15*(x["earlier"]+y["earlier"])
        change=(int(x["gain"] or y["gain"]),int(x["loss"] or y["loss"]))
        op_score=0.0
        if op=="/":
            op_score+=3.5 if RATE.search(q) or "/" in u else -.5
            if "/" in u and _dim(u.split("/")[0])==a["quantity"].dim and _dim(u.split("/")[1])==b["quantity"].dim:
                op_score+=1.0
        elif op=="*":
            compound=[v for v in (a["unit"],b["unit"]) if "/" in v]
            op_score+=3.5 if compound and any(
                _dim(v.split("/")[1]) in (a["quantity"].dim,b["quantity"].dim) for v in compound
            ) and _dim(u)==_dim(compound[0].split("/")[0]) else 0.0
            if RATE.search(q) and "/" in u:
                op_score-=1.0
        elif op=="+":
            op_score+=2.0 if AGG.search(q) else .5
            op_score+=2.0*change[0]-2.25*change[1]
            if REMAIN.search(q) and change==(0,0):
                op_score-=.5
        else:
            op_score+=2.75*y["loss"]-2.75*x["loss"]-2.25*change[0]
            op_score+=1.25*x["start"]-1.0*y["start"]
            op_score+=1.0 if REMAIN.search(q) and change[1] else 0.0
            if AGG.search(q) and not change[1]:
                op_score-=1.0
        score=unit_score+relevance+op_score
        scores.append(dict(program=program,score=score,eligible=True,reason=None,
                           parts=dict(unit=unit_score,relevance=relevance,operation=op_score)))

    ranked=sorted((p for p in scores if p["eligible"]),key=lambda p:-p["score"])
    out=dict(scores=scores,prediction=None,reason="no_dimension_compatible_source",best_score=None,gap=None)
    if ranked:
        out["best_score"]=ranked[0]["score"]
        out["gap"]=ranked[0]["score"]-ranked[1]["score"] if len(ranked)>1 else None
        if ranked[0]["score"]<POLICY["min_score"]:
            out["reason"]="weak_surface_support"
        elif out["gap"] is not None and out["gap"]<POLICY["min_gap"]:
            out["reason"]="ambiguous_surface_support"
        else:
            out.update(prediction=ranked[0]["program"],reason=None)
    return out


def predict(row,target_units=None,*,programs=None):
    return score_row(row,target_units,programs=programs)["prediction"]


lexical_baseline=predict
