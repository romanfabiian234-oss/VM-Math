"""Ground a ProofWriter-style one-variable theory only where a query needs it."""
from collections import defaultdict
from goal_index import GroundIndex
from proofwriter_owa import V, ground


class LazyGround:
    def __init__(self,facts,rules,domain_queries):
        self.facts=set(facts)
        self.names={a for x in (*facts,*domain_queries) for a in x.args}
        self.rules=defaultdict(list)
        for r in rules:
            self.names.update(x for a in (*r.body,r.head) for x in a.args if x!=V)
            self.rules[r.head.pred,r.head.pos,len(r.head.args)].append(r)
        self.memo={}

    def groundings(self,target):
        if target in self.memo:
            return self.memo[target]
        edges=[]
        for r in self.rules.get((target.pred,target.pos,len(target.args)),()):
            bound=None
            compatible=True
            for attr,given in zip(r.head.args,target.args):
                if attr==V:
                    if bound is not None and bound!=given:
                        compatible=False
                        break
                    bound=given
                elif attr!=given:
                    compatible=False
                    break
            if compatible:
                possibilities=((bound,) if bound is not None else self.names
                               if any(V in x.args for x in r.body) else ("",))
                for x in possibilities:
                    edges.append((tuple(ground(p,x) for p in r.body),target))
        self.memo[target]=tuple(edges)
        return self.memo[target]

    def answer(self,goal_atoms,*,rule_cap=None):
        goal_atoms=frozenset(goal_atoms)
        frontier=list(goal_atoms)
        targets=set(goal_atoms)
        rules=[]
        while frontier:
            a=frontier.pop()
            for body,head in self.groundings(a):
                if rule_cap is not None and len(rules)>=rule_cap:
                    return None
                rules.append((body,head))
                for p in body:
                    if p not in targets:
                        targets.add(p)
                        frontier.append(p)
        reached,visits,total=GroundIndex(self.facts & targets,rules).answer()
        return reached & goal_atoms,visits,total


def broad_dependency(rules,goals):
    """Conservative predicate reachability check; no grounding and no query label."""
    by_head=defaultdict(list)
    for r in rules:
        key=(r.head.pred,r.head.pos,len(r.head.args))
        by_head[key].append(r)
    pred=lambda a:(a.pred,a.pos,len(a.args))
    visited={pred(g) for g in goals}
    todo=list(visited)
    while todo:
        for r in by_head.get(todo.pop(),()):
            if V not in r.head.args and any(V in a.args for a in r.body):
                return True
            for a in r.body:
                k=pred(a)
                if k not in visited:
                    visited.add(k)
                    todo.append(k)
    return False


def exact_auto(facts,rules,goals):
    """Exact routing: prefer lazy only for a few entities and no global join."""
    from proofwriter_owa import closure
    facts,rules,goals=tuple(facts),tuple(rules),tuple(goals)
    names={x for a in (*facts,*goals) for x in a.args}
    for r in rules:
        names.update(x for a in (*r.body,r.head) for x in a.args if x!=V)
    if len(names)>80:
        raise ValueError("domain bound")
    nquery=len({x for a in goals for x in a.args})
    if len(names)>=8 and nquery*4<=len(names) and not broad_dependency(rules,goals):
        return LazyGround(facts,rules,goals).answer(goals)[0],"lazy"
    return closure(facts,rules,extra=goals)&set(goals),"full"


def exact_budgeted(facts,rules,goals):
    """Limit speculative grounding and switch to full decision if it grows."""
    from proofwriter_owa import closure
    facts,rules,goals=tuple(facts),tuple(rules),tuple(goals)
    planner=LazyGround(facts,rules,goals)
    n=len(planner.names)
    if n>80:
        raise ValueError("domain bound")
    expected=sum(n if any(V in a.args for a in (*r.body,r.head)) else 1
                 for r in rules)
    # If full expansion is already cheap, avoid paying for a failed attempt.
    if expected>=128 and len({p for g in goals for p in g.args})<=n//3:
        result=planner.answer(goals,rule_cap=expected//3)
        if result is not None:
            return result[0],"lazy"
        return closure(facts,rules,extra=goals)&set(goals),"cap-to-full"
    return closure(facts,rules,extra=goals)&set(goals),"full"
