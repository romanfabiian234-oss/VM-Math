"""Complete ground Horn entailment with batch amortization and scope diagnostics."""
from collections import defaultdict, deque


class GroundIndex:
    def __init__(self, facts, rules):
        self.facts = frozenset(facts)
        self.rules = tuple((frozenset(body), out) for body, out in rules)
        self.parents = defaultdict(list)
        self.consumers = defaultdict(list)
        self.empty = []
        for j, (body, out) in enumerate(self.rules):
            self.parents[out].append(j)
            if not body:
                self.empty.append(j)
            for a in body:
                self.consumers[a].append(j)

    def answer(self, queries=None):
        if queries is None:
            selected = None
            known = set(self.facts)
        else:
            queries = frozenset(queries)
            active = set(queries)
            selected = set()
            todo = list(active)
            while todo:
                for i in self.parents.get(todo.pop(),()):
                    selected.add(i)
                    for a in self.rules[i][0] - active:
                        active.add(a)
                        todo.append(a)
            known = set(self.facts & active)
        todo = deque(known)
        counts = {}
        edge_visits = 0
        for i in self.empty:
            if selected is None or i in selected:
                out = self.rules[i][1]
                if out not in known:
                    todo.append(out)
                    known.add(out)
        while todo:
            for i in self.consumers.get(todo.popleft(),()):
                edge_visits += 1
                if selected is not None and i not in selected:
                    continue
                body,out = self.rules[i]
                counts[i] = counts.get(i,len(body))-1
                if not counts[i] and out not in known:
                    todo.append(out)
                    known.add(out)
        return (known if queries is None else known & set(queries),
                edge_visits, len(self.rules) if selected is None else len(selected))
