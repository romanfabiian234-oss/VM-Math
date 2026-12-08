"""Original train/dev goal-conditioned register edits; no fixture reads.

Each row has a frozen initial six-register tuple, eight visible add/sub writes
and a sparse conjunctive goal. All shortest next actions are enumerated offline.
This module is training supervision only, not a runtime planning fallback.
"""
from itertools import combinations
from random import Random


FAMILIES = {
    'successive_links': (
        ('+',2,0,1),('-',2,0,1),('+',3,2,1),('-',3,2,1),
        ('+',4,3,0),('-',4,3,0),('+',5,4,3),('-',5,4,3),
    ),
    'accumulator_fork': (
        ('+',2,2,0),('-',2,2,0),('+',3,2,1),('-',3,2,1),
        ('+',4,3,0),('-',4,3,1),('+',5,2,3),('-',5,4,2),
    ),
    'coupled_state': (
        ('+',2,3,0),('-',2,3,0),('+',3,2,1),('-',3,2,1),
        ('+',4,2,3),('-',4,3,2),('+',5,4,0),('-',5,4,1),
    ),
    'competing_source_routes': (
        ('+',2,0,3),('+',2,3,0),('+',3,2,1),('-',3,2,1),
        ('-',4,3,0),('+',4,2,3),('+',5,4,1),('-',5,4,2),
    ),
}


def _step(state, instr):
    op,dst,left,right=instr
    x=state[left]+state[right] if op=='+' else state[left]-state[right]
    if not -2048<=x<=2047:
        return None
    return state[:dst]+(x,)+state[dst+1:]


def _explore(initial, menu, cap):
    """Breadth-first layers, and a bit mask of shortest root actions."""
    layers=[[initial]]
    depth={initial:0}
    root={initial:0}
    edges={}
    for d in range(cap):
        fresh=[]
        for before in layers[d]:
            links=[]
            for i,action in enumerate(menu):
                after=_step(before,action)
                if after is None:
                    continue
                previous=depth.get(after)
                if previous is None:
                    depth[after]=d+1
                    root[after]=0
                    fresh.append(after)
                elif previous!=d+1:
                    continue
                root[after]|=(1<<i) if d==0 else root[before]
                links.append((i,after))
            edges[before]=links
        layers.append(fresh)
    return layers,root,edges


def _part(state, slots):
    return tuple((j,state[j]) for j in slots)


def _goals(layers, root, mutable):
    """Project only complete reachable states; earliest projection is optimal."""
    views=[(j,) for j in mutable]+list(combinations(mutable,2))
    seen=set()
    for layer in layers[:-1]:
        for state in layer:
            for v in views:
                seen.add(_part(state,v))
    out={}
    for state in layers[-1]:
        for v in views:
            goal=_part(state,v)
            if goal not in seen:
                out[goal]=out.get(goal,0)|root[state]
    return out


def _solutions(layers, edges, goal):
    """All goal-optimal states and actions, never greedy local tie-breaking."""
    cap=len(layers)-1
    terminal={state for state in layers[-1] if all(state[j]==v for j,v in goal)}
    if not terminal:
        return []
    alive=set(terminal)
    policy={}
    for layer in reversed(layers[:-1]):
        for s in layer:
            choices=[(i,t) for i,t in edges[s] if t in alive]
            if choices:
                policy[s]=choices
                alive.add(s)
    if layers[0][0] not in alive:
        return []
    forward={layers[0][0]}
    out=[]
    for d in range(cap+1):
        after=set()
        for s in sorted(forward):
            choices=policy.get(s,[])
            if d==cap:
                assert s in terminal and not choices
            else:
                assert choices
            out.append(dict(state=list(s),remaining=cap-d,
                            actions=[i for i,_ in choices],
                            next_states=[list(t) for _,t in choices]))
            after.update(t for _,t in choices)
        forward=after
    return out


def _draw(family, rng, dev):
    layout=list(range(6));rng.shuffle(layout)
    values=[]
    for i in range(6):
        if i<2:
            v=rng.randrange(10,23) if dev else rng.randrange(2,10)
            v*=rng.choice((-1,1))
        else:
            v=rng.randrange(-21,22) if dev else rng.randrange(-9,10)
        values.append(v)
    # Physical label permutations are independent of the compressed menu.
    initial=[0]*6
    for i,j in enumerate(layout):initial[j]=values[i]
    menu=[(op,layout[d],layout[l],layout[r]) for op,d,l,r in FAMILIES[family]]
    rng.shuffle(menu)
    assert len(set(menu))==8 and len({r[1] for r in menu})==4
    return tuple(initial),tuple(menu),sorted(layout[2:])


def _pair_rows(seed, parents, dev):
    if type(seed) is not int or type(parents) is not int or not 1<=parents<=512:
        raise ValueError('integer seed and 1..512 parent count required')
    split='dev' if dev else 'train'
    rng=Random(seed ^ (0x1834D151 if dev else 0x4BFCA463))
    families=tuple(FAMILIES)
    seen=set()
    out=[]
    for group in range(parents):
        family=families[group%len(families)]
        cap=(4 if dev else 2)+(group//len(families))%2
        for _ in range(300):
            initial,menu,mutable=_draw(family,rng,dev)
            key=initial,menu
            if key in seen:
                continue
            layers,root,edges=_explore(initial,menu,cap)
            options=_goals(layers,root,mutable)
            if len(set(options.values()))<2:
                continue
            names=list(options);rng.shuffle(names)
            a=names[0]
            different=[b for b in names[1:] if options[a]!=options[b]]
            if not different:
                continue
            # The targets must actually change the optimal decision. Include
            # overlap on some parents; do not force artificial unique roots.
            if group%3==0:
                group2=[b for b in different if options[a]&options[b]]
            else:
                group2=[b for b in different if not options[a]&options[b]]
            b=(group2 or different)[0]
            seen.add(key)
            break
        else:
            raise RuntimeError(f'cannot generate paired {family} goal at horizon {cap}')

        parent=f'register-goal-{split}-{seed}-{group:04d}'
        for tag,goal in zip('ab',(a,b)):
            teaching=_solutions(layers,edges,goal)
            assert teaching and tuple(teaching[0]['state'])==initial
            root_actions=[j for j in range(8) if (options[goal]>>j)&1]
            assert root_actions==teaching[0]['actions']
            by={tuple(x['state']):x for x in teaching}
            here=initial
            witness=[]
            for _ in range(cap):
                x=by[here]
                witness.append(x['actions'][0])
                here=tuple(x['next_states'][0])
            assert all(here[j]==v for j,v in goal)
            out.append(dict(id=parent+'-'+tag,parent=parent,family=family,
                initial=list(initial),menu=list(map(list,menu)),goal=list(map(list,goal)),
                cap=cap,witness=witness,optimal_actions=root_actions,teaching=teaching))
    return out


def training_rows(seed,parents=128):
    """Train only: 2–3 minimum edits, two distinct goals with different optimal roots."""
    return _pair_rows(seed,parents,False)


def development_rows(seed,parents=24):
    """Generated dev only: 4–5 minimum edits and a different numeric regime."""
    return _pair_rows(seed,parents,True)


def teach_states(row):
    """Recompute independent offline shortest-state supervision for a generated row."""
    if not row.get('id','').startswith(('register-goal-train-', 'register-goal-dev-')):
        raise ValueError('training/dev rows only')
    initial=tuple(row['initial'])
    menu=tuple(map(tuple,row['menu']))
    goal=tuple(map(tuple,row['goal']))
    layers,_,edges=_explore(initial,menu,row['cap'])
    assert not any(all(s[j]==v for j,v in goal) for layer in layers[:-1] for s in layer)
    return _solutions(layers,edges,goal)
