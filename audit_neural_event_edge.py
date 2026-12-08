"""Query-blind event/numeral coverage and sealed event-edge ranking audit."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time


# No held-derived lexicons. Hyperparameters are fixed before seeing any keys.
LEXICAL_POLICY={"event":1.0,"near":0.45,"query_bigrams":0.45,"outside_event_penalty":0.28,
                "minimum":0.31,"margin":0.12,"window":6}
WORD=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
NUMBER=re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:\s*/\s*\d+)?(?:\s?%)?(?![A-Za-z0-9_])|"
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"(?:\s+(?:hundred|thousand|million))?\b|\b(?:half|quarter|dozen)\b",re.I)
BREAK=re.compile(r"[.!?]+(?=\s|$)|[;\n]+")
STOP=frozenset(("a","an","the","and","or","if","as","is","are","was","were","be","been","being","it","its",
                "they","them","their","he","she","his","her","did","does","do","can","could","will","would",
                "have","has","had","how","what","which","many","much","there","those","that","this"))
MAX_EVENTS=100
MAX_QUANTITIES=200


def _need(ok,label):
    if not ok:raise ValueError(label)


def _contain(outer,inner):
    return outer[0]<=inner[0]<inner[1]<=outer[1]


def _pair(item):
    return item["start"],item["end"]


def extract_candidates(story):
    """All bounded sentence/fragments, numerals, and their permissive product.

    The same text always yields the same events, quantities and edges; this
    function has no query or gold argument. Physical sentence containment
    is evaluated as a separate coverage gate, not smuggled into this set.
    """
    _need(isinstance(story,str) and 0<len(story)<=5000,"story outside extraction bound")
    events=[];start=0
    def put(a,b):
        while a<b and story[a].isspace():a+=1
        while a<b and story[b-1].isspace():b-=1
        if a<b and WORD.search(story,a,b):
            events.append(dict(id=f"e{len(events)}",start=a,end=b))
    for m in BREAK.finditer(story):
        if m[0]=="." and story[max(0,m.start()-3):m.start()].casefold() in ("mr","mrs"," ms"," dr"):
            continue
        put(start,m.end());start=m.end()
    put(start,len(story))
    quantities=[]
    for m in NUMBER.finditer(story):
        a,b=m.span()
        quantities.append(dict(id=f"q{len(quantities)}",start=a,end=b))
    _need(len(events)<=MAX_EVENTS and len(quantities)<=MAX_QUANTITIES,"too many candidates")
    return dict(events=events,quantities=quantities,
                edges=[[e["id"],q["id"]] for e in events for q in quantities])


def _span(value,story,label):
    if isinstance(value,dict):
        loc=(value.get("start"),value.get("end"))
        shown=value.get("text",value.get("quote"))
    elif isinstance(value,(tuple,list)) and len(value)==2:
        loc=tuple(value);shown=None
    elif isinstance(value,str):
        _need(bool(value) and story.count(value)==1,f"{label} quote is not a unique physical span")
        at=story.index(value);loc=(at,at+len(value));shown=value
    else:raise ValueError(f"invalid {label} span")
    a,b=loc
    _need(type(a) is int and type(b) is int and 0<=a<b<=len(story),f"invalid {label} offsets")
    _need(shown is None or shown==story[a:b],f"{label} quote differs from the source span")
    return loc


def _edges(raw,events,qty):
    known_e={x["id"] for x in events};known_q={x["id"] for x in qty}
    allowed=set(); ze=0
    for z in raw:
        if isinstance(z,dict):
            z=(z.get("event_id",z.get("event")),z.get("quantity_id",z.get("quantity")))
        elif isinstance(z,(list,tuple)) and len(z)==2:z=tuple(z)
        else:raise ValueError("malformed event-edge pair")
        _need(z[0] in known_e and z[1] in known_q and z not in allowed,"illegal/duplicate event edge")
        allowed.add(z);ze+=1
    _need(ze<=MAX_EVENTS*MAX_QUANTITIES,"edge count bound")
    return allowed


def candidates_for(row):
    """Return sanitized supplied candidates or the frozen generic extraction."""
    story=row["story"]
    _need(isinstance(story,str) and 0<len(story)<=5000,"story outside extraction bound")
    if "events" not in row and "quantities" not in row:return extract_candidates(story)
    out={}
    for label,cap in (("events",MAX_EVENTS),("quantities",MAX_QUANTITIES)):
        values=row[label]
        _need(isinstance(values,list) and len(values)<=cap,"invalid candidate inventory")
        ids=set(); spans=set(); checked=[]
        for item in values:
            _need(isinstance(item,dict) and set(item)=={"id","start","end"},"candidate carries non-source metadata")
            ident=item["id"]
            _need(type(ident) in (str,int) and ident!="" and ident not in ids,"duplicate candidate ID")
            a,b=_span(item,story,label)
            _need((a,b) not in spans,"duplicate candidate span")
            ids.add(ident);spans.add((a,b));checked.append(dict(id=ident,start=a,end=b))
        out[label]=checked
    default=[[e["id"],q["id"]] for e in out["events"] for q in out["quantities"]]
    raw=row.get("edges",default)
    _need(isinstance(raw,list),"invalid edge inventory")
    expected=_edges(raw,out["events"],out["quantities"])
    # Maintain source order independent of any optional edge array ordering.
    out["edges"]=[u for u in default if tuple(u) in expected]
    return out


def _forms(text):
    out=[]
    for m in WORD.finditer(text):
        w=m[0].casefold()
        if w in STOP:continue
        if len(w)>5 and w.endswith("ies"):w=w[:-3]+"y"
        elif len(w)>4 and w.endswith("ing"):w=w[:-3]
        elif len(w)>4 and w.endswith("ed"):w=w[:-2]
        elif len(w)>3 and w.endswith("s"):w=w[:-1]
        out.append(w)
    return out


def lexical_scores(row,candidates=None):
    """Fixed textual baseline; never reads status, roles or gold offsets."""
    story,query=row["story"],row["query"]
    _need(isinstance(query,str) and 0<len(query)<=1200,"query outside scoring bound")
    ca=candidates_for(row) if candidates is None else candidates
    events,qty=ca["events"],ca["quantities"]
    q=_forms(query); qs=set(q); q2=set(zip(q,q[1:]))
    per_event={e["id"]:_forms(story[e["start"]:e["end"]]) for e in events}
    frequency=Counter(x for s in per_event.values() for x in set(s))
    weights={w:1+math.log((1+len(events))/(1+frequency[w])) for w in qs}
    total=sum(weights.values()) or 1.0
    def share(tokens):
        return sum(weights[x] for x in sorted(qs&set(tokens)))/total
    evt={e["id"]:(
        LEXICAL_POLICY["event"]*share(per_event[e["id"]])+
        LEXICAL_POLICY["query_bigrams"]*len(q2&set(zip(per_event[e["id"]],per_event[e["id"]][1:])))/max(1,len(q2)),
        _pair(e)) for e in events}
    near={}
    token=list(WORD.finditer(story))
    for x in qty:
        a,b=_pair(x);w=LEXICAL_POLICY["window"]
        left=[m for m in token if m.end()<=a][-w:]
        right=[m for m in token if m.start()>=b][:w]
        visible=" ".join(m[0] for m in left+right)
        near[x["id"]]=(share(_forms(visible)),(a,b))
    scores=[]
    for i,j in ca["edges"]:
        base,ep=evt[i];close,qp=near[j]
        val=base+LEXICAL_POLICY["near"]*close
        if not _contain(ep,qp):val-=LEXICAL_POLICY["outside_event_penalty"]
        scores.append(dict(event_id=i,quantity_id=j,score=val))
    order=sorted(enumerate(scores),key=lambda z:(-z[1]["score"],z[0]))
    guess=None
    if order:
        s=order[0][1]
        gap=s["score"]-order[1][1]["score"] if len(order)>1 else math.inf
        if s["score"]>=LEXICAL_POLICY["minimum"] and gap>=LEXICAL_POLICY["margin"]:
            guess=[s["event_id"],s["quantity_id"]]
    return dict(scores=scores,prediction=guess,
                none_score=LEXICAL_POLICY["minimum"],abstention_margin=LEXICAL_POLICY["margin"])


def lexical_baseline(row,candidates=None):
    """Return the selected pair [event ID, quantity ID], or refuse."""
    return lexical_scores(row,candidates)["prediction"]


def exact_coverage(row,key,candidate):
    """Source keys are evaluated only here and never enter ranking inputs."""
    story=row["story"]
    event=_span(key["event_span"],story,"gold event")
    q=_span(key["quantity_span"],story,"gold quantity")
    found=list(NUMBER.finditer(story,q[0],q[1]))
    # Exact inner numeral coordinates allow a gold span to include its unit.
    literal=found[0].span() if len(found)==1 else q
    ev={e["id"]:_pair(e) for e in candidate["events"]}
    qu={x["id"]:_pair(x) for x in candidate["quantities"]}
    good_e={i for i,x in ev.items() if _contain(x,event)}
    good_q={i for i,x in qu.items() if _contain(x,literal) and _contain(q,literal) and
            (x==literal or x==q or (_contain(q,x) and len(list(NUMBER.finditer(story,x[0],x[1])))==1))}
    hits={tuple(z) for z in candidate["edges"] if z[0] in good_e and z[1] in good_q}
    contained={z for z in hits if _contain(ev[z[0]],qu[z[1]])}
    return dict(event=good_e,quantity=good_q,edges=hits,contained=contained,
                event_exact_boundary={i for i in good_e if ev[i]==event})


def _normalized(text,mask=False):
    if mask:
        text=NUMBER.sub(" XNUM ",text)
        # Coarse name mask only; report separately, not proof of derivational independence.
        text=re.sub(r"(?<![.!?] )\b[A-Z][a-z]+\b"," XNAME ",text)
    return tuple(re.findall(r"[a-z]+|\d+",text.casefold()))


def _grams(tokens):
    return {tokens[i:i+4] for i in range(max(0,len(tokens)-3))}


def overlap_rows(rows,prior):
    """Simple provenance, exact, mask and 4-gram comparison to fixed older rows."""
    old_parents={r.get("parent") for r in prior if r.get("parent") is not None}
    exact=defaultdict(list); masked=defaultdict(list); grams=defaultdict(list)
    for i,d in enumerate(prior):
        text=d.get("story",d.get("text",d.get("question")))
        if not isinstance(text,str):continue
        near=_normalized(text,True); gs=_grams(near)
        tag=d.get("id",i)
        exact[_normalized(text)].append(tag);masked[near].append(tag)
        for g in gs:grams[g].append((i,tag,len(gs)))
    hits=[]
    for r in rows:
        text=r["story"]; key=_normalized(text); mk=_normalized(text,True)
        gs=_grams(mk); count=Counter(z for g in gs for z in grams[g])
        ns=[d[1] for d,n in count.items() if n>=4 and 5*n>=4*(len(gs)+d[2]-n)]
        rec=dict(id=r["id"],same_parent=r["parent"] in old_parents,exact=exact.get(key,[]),
                 number_name_mask=masked.get(mk,[]),near_fourgram=ns[:12])
        if any(rec[k] for k in ("same_parent","exact","number_name_mask","near_fourgram")):hits.append(rec)
    return dict(prior_rows=len(prior),hit_rows=len(hits),details=hits)


def _coverage_summary(t,m):
    t["event_containment"]+=int(bool(m["event"]))
    t["exact_event_boundary"]+=int(bool(m["event_exact_boundary"]))
    t["exact_quantity"]+=int(bool(m["quantity"]))
    t["product_edge"]+=int(bool(m["edges"]))
    t["sentence_contained_edge"]+=int(bool(m["contained"]))
    exact={v for v in m["edges"] if v[0] in m["event_exact_boundary"]}
    t["exact_product_edge"]+=int(bool(exact))
    t["exact_sentence_contained_edge"]+=int(bool(exact&m["contained"]))


def _score_prediction(pred,cover,supported,candidates):
    if pred is not None:
        if isinstance(pred,dict):
            pred=[pred.get("event_id",pred.get("event")),pred.get("quantity_id",pred.get("quantity"))]
        _need(isinstance(pred,(list,tuple)) and len(pred)==2,"malformed model edge prediction")
        _need(list(pred) in candidates["edges"],"model predicted an edge outside the frozen candidate set")
        pred=list(pred)
    matched=(pred is None) if not supported else (
        pred is not None and tuple(pred) in cover["edges"] and pred[0] in cover["event_exact_boundary"])
    return dict(prediction=pred,exact_source=bool(matched),false_accept=not supported and pred is not None,
                abstained=pred is None,
                contained_selected=pred is not None and tuple(pred) in cover.get("contained",()))


def audit(rows,gold,*,prior=None,model_scorer=None):
    """Check all rows; never pass keys or support metadata to the scorers."""
    _need(isinstance(rows,list) and isinstance(gold,list) and 1<=len(rows)<=3000 and len(rows)==len(gold),
          "input/key size mismatch")
    key={}
    for g in gold:
        ident=g["id"]
        _need(ident not in key,"duplicated gold row")
        key[ident]=g
    shown_keys={"id","parent","story","query","events","quantities","edges"}
    coverage={q:Counter() for q in ("provided","recomputed")}
    rank_names=("lexical","trained") if model_scorer is not None else ("lexical",)
    totals={q:Counter() for q in rank_names}
    families={q:defaultdict(Counter) for q in rank_names}
    parents={q:defaultdict(list) for q in rank_names}
    details=[];status_parent=defaultdict(list);seen=set();source_by_story={};parent_families=defaultdict(set)
    parent_map={}
    for row in rows:
        _need(isinstance(row,dict) and {"id","parent","story","query"}<=row.keys()
              and row.keys()<=shown_keys,"input carries non-public/incorrect schema")
        ident,parent=row["id"],row["parent"]
        _need(type(ident) is str and bool(ident) and ident not in seen and ident in key
              and type(parent) is str and bool(parent),"invalid row ID/parent")
        seen.add(ident)
        g=key[ident];family=g.get("family","unknown")
        _need(parent==g["parent"] and isinstance(family,str),"gold provenance changed")
        parent_families[parent].add(family)
        status=g["status"]
        _need(status in ("supported","unsupported"),"invalid support label")
        supported=status=="supported"
        status_parent[parent].append(supported)
        if not supported:
            _need(bool(g.get("reason")) and all(g.get(k) is None for k in ("event_span","quantity_span")),
                  "unsupported row has an asserted source or no reason")
        sig=row["story"]
        if sig not in parent_map:parent_map[sig]=parent
        _need(parent_map[sig]==parent,"same physical story assigned to different parents")
        supplied=candidates_for(row)
        if sig not in source_by_story:source_by_story[sig]=supplied
        _need(source_by_story[sig]==supplied,"candidate set changed across queries on same story")
        generic=extract_candidates(sig)
        diagnostics={}
        a=None
        for name,candidate in (("provided",supplied),("recomputed",generic)):
            c=coverage[name];c["rows"]+=1;c[status]+=1
            c["event_candidates"]+=len(candidate["events"])
            c["quantity_candidates"]+=len(candidate["quantities"])
            c["edge_candidates"]+=len(candidate["edges"])
            if supported:
                hit=exact_coverage(row,g,candidate);_coverage_summary(c,hit)
                if name=="provided":a=hit
                diagnostics[name]={k:len(v) for k,v in hit.items()}
            else:
                c["unsupported_with_any_candidate"]+=int(bool(candidate["edges"]))
                diagnostics[name]=dict(has_candidate=bool(candidate["edges"]))
                if name=="provided":a={}
        visible={k:row[k] for k in ("id","parent","story","query")}
        visible.update(supplied)
        predicted={"lexical":lexical_scores(visible,supplied)}
        if model_scorer is not None:
            predicted["trained"]=model_scorer(visible)
        attrs={}
        for name,tr in predicted.items():
            p=_score_prediction(tr["prediction"],a,supported,supplied)
            attrs[name]=p
            q=dict(rows=1,supported=int(supported),unsupported=int(not supported),
                   exact_sources=int(p["exact_source"]),exact_supported=int(supported and p["exact_source"]),
                   false_accepts=int(p["false_accept"]),abstentions=int(p["abstained"]),
                   false_unsupported=int(supported and p["abstained"]))
            totals[name].update(q);families[name][family].update(q)
            parents[name][parent].append(dict(id=ident,family=family,supported=supported,**p))
        details.append(dict(id=ident,parent=parent,family=family,status=status,sources=diagnostics,rankings=attrs))
    den=Counter(supported=sum(sum(v) for v in status_parent.values()),stories=len(status_parent),rows=len(rows))
    den["unsupported"]=den["rows"]-den["supported"]
    for p,v in status_parent.items():
        den[f"support_pattern_{len(v)}_{sum(v)}"]+=1
    protocol=(den["rows"]==48 and den["stories"]==24 and den["supported"]==32
              and den["support_pattern_2_2"]==12 and den["support_pattern_2_1"]==8
              and den["support_pattern_2_0"]==4 and all(len(x)==1 for x in parent_families.values()))
    rank={}
    for name in rank_names:
        by_parent={}
        for p,results in parents[name].items():
            by_parent[p]=dict(rows=results,full_source_pair=len(results)==2 and all(x["exact_source"] for x in results))
        rank[name]=dict(totals[name],by_parent=by_parent,by_family=families[name],
                        full_source_pairs=sum(v["full_source_pair"] for v in by_parent.values()))
    available={n:c["exact_product_edge"] for n,c in coverage.items()}
    gate=dict(required_supported_rows=32,required_exact_edges=28,passed=bool(protocol and max(available.values())>=28),
              candidate_scope="exact event boundary and physical numeral span in permissive product",
              by_candidate_set={n:bool(protocol and v>=28) for n,v in available.items()})
    return dict(preflight=dict(**coverage,gate=gate,denominators=den,protocol=protocol),
                rankings=rank,details=details,
                overlap=overlap_rows(rows,prior) if prior is not None else None,
                lexical_policy=LEXICAL_POLICY,
                caveat="source-edge metrics only; role, actor and time labels are not output classes of either edge scorer")


def _load(path,expected=None):
    raw=Path(path).read_bytes();_need(len(raw)<=16_000_000,"panel exceeds input byte cap")
    d=sha256(raw).hexdigest()
    _need(expected is None or d==expected,"input checksum does not match frozen artifact")
    data=json.loads(raw)
    if isinstance(data,dict):data=data["rows"]
    return data,d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs","--input",required=True,type=Path)
    p.add_argument("--key","--gold",required=True,type=Path)
    p.add_argument("--expect-input-sha")
    p.add_argument("--expect-key-sha")
    p.add_argument("--prior",action="append",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--out",type=Path)
    a=p.parse_args();wall,cpu=perf_counter(),process_time()
    rows,h=_load(a.inputs,a.expect_input_sha);gold,k=_load(a.key,a.expect_key_sha)
    old=None if a.prior is None else [r for path in a.prior for r in _load(path)[0]]
    scorer=None;weights=None
    if a.weights is not None:
        import torch
        from train_neural_event_edge_linker import load_linker,score_row
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        m,meta=load_linker(a.weights)
        scorer=lambda r:score_row(m,r)
        weights=dict(sha256=sha256(a.weights.read_bytes()).hexdigest(),metadata=meta)
    report=audit(rows,gold,prior=old,model_scorer=scorer)
    report.update(inputs_sha256=h,key_sha256=k,weights=weights,
                  wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    result=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        target=None
        try:
            with NamedTemporaryFile("w",encoding="utf-8",dir=a.out.parent,
                                    prefix=a.out.name+".",suffix=".tmp",delete=False) as temp:
                target=Path(temp.name)
                temp.write(result)
                temp.flush()
                os.fsync(temp.fileno())
            # Link atomically without clobbering an already sealed result.
            os.link(target,a.out)
        finally:
            if target is not None:target.unlink(missing_ok=True)
    else:print(result,end="")


if __name__=="__main__":
    main()
