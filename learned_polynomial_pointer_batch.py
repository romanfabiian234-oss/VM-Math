"""Opt-in active-row vectorization of learned polynomial pointer selection."""

import numpy as np
import torch

from learned_polynomial_pointer_trace import _check, _graph, _leaves, verify_trace
from train_polynomial_pointer_compiler import MAX, features, ready


@torch.inference_mode()
def select_traces(model,graphs,address_seeds):
    """Return up to 64 independent trace results in input order.

    Each row uses exactly its scalar graph/address features. Candidate and
    liveness rules, first-index argmax and immutable action provenance are
    unchanged. Floating-point kernel reductions can differ when vectorized;
    no batched prediction is replaced with a sequential result.
    """
    if (not isinstance(graphs,(list,tuple)) or not 1<=len(graphs)<=64
            or not isinstance(address_seeds,(list,tuple,np.ndarray))
            or len(address_seeds)!=len(graphs)):
        raise ValueError("expected 1–64 independent graphs and one address seed per graph")
    graphs=[_graph(g) for g in graphs]
    n=len(graphs)
    data=[features(g,np.random.default_rng(s)) for g,s in zip(graphs,address_seeds,strict=True)]
    meta,addresses=(torch.from_numpy(np.stack(z)) for z in zip(*(x[:2] for x in data),strict=True))
    live=[v[2] for v in data]
    visible=[_leaves(g) for g in graphs]
    keys=model.key(addresses)
    h=model.start[None].expand(n,-1).clone()
    actions=[[] for _ in graphs]
    results=[None]*n
    active=list(range(n))
    rounds=[0]*n

    def finish(i,status,reason=None,*,stop=False):
        results[i]=dict(status=status,reason=reason,actions=actions[i],
                        visited_nodes=len(visible[i]),stop=stop)

    while active:
        live_rows=[]
        for i in active:
            if rounds[i]>=len(graphs[i])+1:
                finish(i,"refused","action_bound")
            else:
                rounds[i]+=1
                live_rows.append(i)
        if not live_rows:
            break
        ids=torch.tensor(live_rows,dtype=torch.long)
        checks=[ready(graphs[i],live[i]) for i in live_rows]
        can=np.stack([x[0] for x in checks])
        state=torch.from_numpy(np.stack([live[i] for i in live_rows]))
        scores,new_h=model.stage(meta[ids],torch.from_numpy(can),state,h[ids])
        h[ids]=new_h
        predictions=scores.argmax(1)
        nodes=predictions.tolist()
        arg_rows=[]
        for j,(i,node) in enumerate(zip(live_rows,nodes,strict=True)):
            if node==MAX:
                if checks[j][1]:
                    finish(i,"refused","premature_stop",stop=True)
                else:
                    verify_trace(graphs[i],actions[i])
                    finish(i,"ok",stop=True)
            else:
                arg_rows.append(j)
        active=[]
        if not arg_rows:
            break
        arg_ids=ids[arg_rows]
        picked=predictions[arg_rows]
        args=model.arguments(meta[arg_ids],keys[arg_ids],state[arg_rows],new_h[arg_rows],picked)
        left,right,op=(v.argmax(1).tolist() for v in args)
        for j,a,b,o in zip(arg_rows,left,right,op,strict=True):
            i,node=live_rows[j],nodes[j]
            event=dict(node=node,op=o,left=a,right=b)
            actions[i].append(event)
            if not can[j,node]:
                finish(i,"refused","pointer_or_opcode_mismatch")
                continue
            try:
                _check(graphs[i],visible[i],event)
            except ValueError as err:
                finish(i,"refused",str(err))
                continue
            live[i][node]=True
            visible[i].add(node)
            active.append(i)
    if any(x is None for x in results):
        raise AssertionError("unfinished batched pointer trace")
    return results


select_trace_batch=select_traces
select_batch=select_traces
