"""Successor-aware register planning under the same counted ALU budget."""
from math import exp,isfinite,log

from neural_register_goal_runtime import _adapter,_limits,_result,independent_replay,validate_row


def search_successors(row,scorer,model,backend,routes,*,beam_width=3,expansion_cap=96,trace=False):
    """Expose only the outcomes of genuinely counted, typed arithmetic edits."""
    expanded=scored=0
    try:
        _limits(beam_width,expansion_cap)
        st,menu,goal,cap=validate_row(row)
        apply=_adapter(backend,routes)
        live=[(0.,st,())]
        seen={st}
        for depth in range(cap+1):
            offered={}
            end=min(expansion_cap,expanded+max(len(menu),(expansion_cap-expanded)//(cap-depth))) if depth<cap else expanded
            for value,x,path in live:
                outcomes=[None]*len(menu)
                if depth<cap:
                    # A new state may propose STOP even at the exact action
                    # budget boundary. The other candidates use real ALU.
                    for j,action in enumerate(menu):
                        if expanded>=end:break
                        expanded+=1
                        y=apply(x,action)
                        if y is not None and y not in seen:
                            outcomes[j]=y
                logits=scorer(model,x,menu,goal,outcomes)
                if (not isinstance(logits,(list,tuple)) or len(logits)!=len(outcomes)+1 or
                       any(type(s) not in (int,float) or not isfinite(s) for s in logits)):
                    raise ValueError("untrusted successor ranking")
                indices=[j for j,o in enumerate(outcomes) if o is not None]+[len(menu)]
                indices.sort(key=lambda j:(-logits[j],j))
                peak=logits[indices[0]]
                norm=peak+log(sum(exp(logits[j]-peak) for j in indices))
                scored+=len(indices)
                if logits[-1]>=0 and len(menu) in indices[:beam_width]:
                    cert=independent_replay(st,menu,path,goal,cap)
                    if cert is not None and cert[-1]==x:
                        return _result("solved",None,expanded,scored,path,cert,trace)
                for j in indices:
                    if j==len(menu):
                        continue
                    y=outcomes[j]
                    rank=value+logits[j]-norm
                    p=(*path,j)
                    prior=offered.get(y)
                    if prior is None or (rank,tuple(-t for t in p))>(prior[0],tuple(-t for t in prior[1])):
                        offered[y]=(rank,p)
            if not offered:
                break
            selected=sorted(((rank,y,path) for y,(rank,path) in offered.items()),
                            key=lambda z:(-z[0],z[2]))[:beam_width]
            seen.update(y for _,y,_ in selected)
            live=selected
        return _result("refused","expansion_budget_exhausted" if expanded>=expansion_cap else "no_certified_stop",
                       expanded,scored)
    except (ValueError,TypeError,OverflowError) as e:
        return _result("refused",str(e),expanded,scored)
