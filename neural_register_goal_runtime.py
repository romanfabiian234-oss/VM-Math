"""Opt-in bounded goal-directed integer-register planning with replay certification."""
from math import isfinite,log,exp

from experimental_neural_radical_interval import pack_bound
from neural_adaptive_control_runtime import LearnedIntegerDispatch,verified_table,_guard_word
from train_polynomial_pointer_compiler import WIDTH

CAP=127


def validate_row(row):
    """Validate public inputs only; no witness or hidden labels are read."""
    if not isinstance(row,dict):
        raise ValueError("expected a public goal row")
    initial=row.get("initial");menu=row.get("menu");goal=row.get("goal");cap=row.get("cap")
    def seq(x):return isinstance(x,(tuple,list))
    def integer(v):return type(v) is int and -CAP<=v<=CAP
    if not seq(initial) or len(initial)!=6 or any(not integer(x) for x in initial):
        raise ValueError("invalid bounded initial registers")
    if not seq(menu) or not 2<=len(menu)<=8 or type(cap) is not int or not 1<=cap<=7:
        raise ValueError("invalid instruction menu or planning cap")
    seen=set()
    for a in menu:
        if (not seq(a) or len(a)!=4 or a[0] not in ("+","-") or
                type(a[1]) is not int or not 0<=a[1]<6 or
                any(type(i) is not int or not 0<=i<6 for i in a[2:]) or tuple(a) in seen):
            raise ValueError("invalid or duplicate typed menu action")
        seen.add(tuple(a))
    if not seq(goal) or not 1<=len(goal)<=3:
        raise ValueError("expected one to three target constraints")
    ids=set()
    for pair in goal:
        if (not seq(pair) or len(pair)!=2 or type(pair[0]) is not int or not 0<=pair[0]<6
                or not integer(pair[1]) or pair[0] in ids):
            raise ValueError("invalid or conflicting target register constraints")
        ids.add(pair[0])
    return tuple(initial),tuple(tuple(a) for a in menu),tuple(tuple(g) for g in goal),cap


def _satisfied(state,goal):
    return all(state[r]==v for r,v in goal)


def independent_replay(initial,menu,path,goal,cap):
    """Exact host verification only after a completed candidate was proposed."""
    if not isinstance(path,(list,tuple)) or len(path)>cap:
        return None
    st=tuple(initial);history=[st];seen={st}
    for a in path:
        if type(a) is not int or not 0<=a<len(menu):
            return None
        op,d,l,r=menu[a]
        value=st[l]+st[r] if op=="+" else st[l]-st[r]
        if not -CAP<=value<=CAP or value==st[d]:
            return None
        w=list(st);w[d]=value;st=tuple(w)
        if st in seen:return None
        seen.add(st);history.append(st)
    return history if _satisfied(st,goal) else None


def _adapter(backend,routes):
    # No ordinary addition/subtraction in the learned executor.
    verified_table(backend[0])
    ar=LearnedIntegerDispatch(backend,routes)
    def step(state,action):
        op,d,l,r=action
        x,y=(pack_bound(str(state[i]),WIDTH) for i in (l,r))
        z=ar.dispatch(0 if op=="+" else 1,[x],[y])[0]
        try:
            sign,bits=_guard_word(z,8)
        except ValueError:
            return None
        value=int("".join(str(int(b)) for b in bits),2)
        value=-value if sign else value
        if not -CAP<=value<=CAP or value==state[d]:
            return None
        w=list(state);w[d]=value
        return tuple(w)
    return step


def _limits(beam_width,expansion_cap):
    if (type(beam_width) is not int or not 1<=beam_width<=16 or type(expansion_cap) is not int
            or not 1<=expansion_cap<=1024):
        raise ValueError("planning budget not within bounded scope")


def _result(status,reason,expanded,scored,path=(),history=None,trace=False):
    return dict(status=status,reason=reason,expanded=expanded,scored=scored,
                path=list(path) if history else [],final=list(history[-1]) if history else None,
                trace=[list(x) for x in history] if history and trace else [])


def search(row,score_policy,model,backend,routes,*,beam_width=3,expansion_cap=96,trace=False):
    """Try scored proposals, certify only a model-proposed STOP, then replay."""
    expanded=scored=0
    try:
        _limits(beam_width,expansion_cap)
        st,menu,goal,cap=validate_row(row)
        apply=_adapter(backend,routes)
        live=[(0.,st,())]
        examined={st}
        for depth in range(cap+1):
            proposals=[]
            for total,state,path in live:
                logits=score_policy(model,state,menu,goal)
                if (not isinstance(logits,(tuple,list)) or len(logits)!=len(menu)+1 or
                        any(type(v) not in (int,float) or not isfinite(v) for v in logits)):
                    raise ValueError("invalid learned proposal logit inventory")
                scored+=len(logits)
                pivot=max(logits)
                offset=pivot+log(sum(exp(v-pivot) for v in logits))
                for j in sorted(range(len(logits)),key=lambda v:(-logits[v],v))[:beam_width]:
                    if j==len(menu):
                        good=independent_replay(st,menu,path,goal,cap)
                        if good is not None and good[-1]==state:
                            return _result("solved",None,expanded,scored,path,good,trace)
                    elif depth<cap:
                        proposals.append((total+logits[j]-offset,state,path,j))
            if depth==cap or not proposals:
                break
            proposals.sort(key=lambda r:(-r[0],r[2],r[3]))
            live=[]
            for total,state,path,j in proposals:
                if expanded>=expansion_cap:
                    break
                expanded+=1
                nxt=apply(state,menu[j])
                if nxt is None or nxt in examined:
                    continue
                examined.add(nxt)
                live.append((total,nxt,(*path,j)))
                if len(live)>=beam_width:
                    break
            if not live:break
        return _result("refused","expansion_budget_exhausted" if expanded>=expansion_cap else "no_certified_stop",
                       expanded,scored)
    except (ValueError,TypeError,OverflowError) as exc:
        return _result("refused",str(exc),expanded,scored)


def beam_baseline(row,backend,routes,*,beam_width=3,expansion_cap=96,trace=False,reserve_depth=False):
    """Exact goal predicate plus bounded L1 ordering; same learned arithmetic."""
    expanded=scored=0
    try:
        _limits(beam_width,expansion_cap)
        initial,menu,goal,cap=validate_row(row)
        step=_adapter(backend,routes)
        pending=[(initial,())];visited={initial}
        for depth in range(cap+1):
            for state,path in pending:
                if _satisfied(state,goal):
                    proof=independent_replay(initial,menu,path,goal,cap)
                    if proof and proof[-1]==state:return _result("solved",None,expanded,scored,path,proof,trace)
            if depth==cap or expanded>=expansion_cap:
                break
            candidates=[]
            cutoff=min(expansion_cap,expanded+max(len(menu),(expansion_cap-expanded)//(cap-depth))) if reserve_depth else expansion_cap
            for state,path in pending:
                for j,a in enumerate(menu):
                    if expanded>=cutoff:break
                    expanded+=1
                    nxt=step(state,a)
                    if nxt is None or nxt in visited:continue
                    visited.add(nxt)
                    d=sum(abs(nxt[i]-t) for i,t in goal)
                    scored+=1
                    candidates.append((d,(*path,j),nxt))
            candidates.sort(key=lambda u:(u[0],u[1]))
            pending=[(s,p) for _,p,s in candidates[:beam_width]]
            if not pending:break
        return _result("refused","expansion_budget_exhausted" if expanded>=expansion_cap else "no_certified_goal",
                       expanded,scored)
    except (ValueError,TypeError,OverflowError) as exc:
        return _result("refused",str(exc),expanded,scored)
