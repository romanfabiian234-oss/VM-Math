"""Opt-in learned conditional outer layouts for hidden-rule induction."""
from __future__ import annotations

import torch

from neural_hidden_rule_atom_inference import (
    GUARDS, MAX_K, MIN_GUARD_CERTAINTY, VALUE_CLASSES, VALUE_OFFSET,
    _bounded_int, _public_episode,
)
from neural_hidden_rule_atom_projection import _project
from neural_hidden_rule_two_stage import (
    OUTER_ARMS, OUTER_GUARD_ID, OUTER_LAYOUTS, _atom_call, predict as _unconditional,
)

# IDs refer to learned atom rows on the supplied physical operand layout.
CONDITIONAL_OUTER = ((3, 0, 1), (8, 4, 0), (10, 0, 4))


def predict(model, episodes, *, mode="conditional", k=16, device=None,
            permute_demo_outputs=False):
    """Status/support adapter; no exhaustive program reconstruction or proof."""
    if mode == "unconditional":
        return _unconditional(model, episodes, k=k, device=device,
                              permute_demo_outputs=permute_demo_outputs)
    if mode != "conditional":
        raise ValueError("mode must be conditional or unconditional")
    if not _bounded_int(k, 1, MAX_K):
        raise ValueError("k must be integer in [1,32]")
    packets = [_public_episode(r, permute_demo_outputs) for r in episodes]
    if not packets:
        return []
    if device is None:
        device = next(iter(model.parameters()), torch.empty(0)).device
    flat = [p for pts, _, _ in packets for p in pts]
    with torch.inference_mode():
        points = torch.tensor(flat, dtype=torch.long, device=device)
        n = len(points)
        g, v = _atom_call(model, points)
        guard = g.float().sigmoid().cpu()
        c1, a1 = v.float().softmax(-1).max(dim=-1)
        del g, v
        y = torch.arange(-VALUE_OFFSET, VALUE_OFFSET+1, device=device).expand(n,-1)
        x0, x1, x2 = [points[:,j,None].expand_as(y) for j in range(3)]
        z = torch.zeros_like(y)
        outer_points = torch.stack((torch.stack((y,z,z),-1),
                                    torch.stack((y,x2,x2),-1),
                                    torch.stack((y,x0,x1),-1))).reshape(-1,3)
        go, vo = _atom_call(model,outer_points)
        g3 = go.reshape(3,n,VALUE_CLASSES,GUARDS)[2]
        val = vo.reshape(3,n,VALUE_CLASSES,*vo.shape[1:])
        gather = torch.arange(n,device=device)[:,None,None]

        def compose(logits, gate_certainty=None):
            c2,a2 = logits.float().softmax(-1).max(-1)
            if gate_certainty is not None:
                c2 = torch.minimum(c2,gate_certainty)
                c2 = torch.where(gate_certainty >= MIN_GUARD_CERTAINTY,c2,0.)
            return a2[gather,a1].cpu(), torch.minimum(c1,c2[gather,a1]).cpu()

        layouts={}
        for i, (name,arm) in enumerate(zip(OUTER_LAYOUTS,OUTER_ARMS)):
            layouts[name]=compose(val[int(i!=0),:,:,OUTER_GUARD_ID,arm])
        for g,a,b in CONDITIONAL_OUTER:
            p = g3[:,:,g].float().sigmoid()
            gate = p.maximum(1-p)
            logits = torch.where((p>=.5)[...,None],val[2,:,:,g,a],val[2,:,:,g,b])
            layouts[f"conditional_{g}_{a}_{b}"]=compose(logits,gate)
        del go, vo, val

        out=[];offset=0
        totals=("demo_atom_match_checks", "branch_factor_admissibility_entries",
                "distinct_arm_existence_checks", "query_factor_projection_entries",
                "compatible_factor_entries", "supported_guard_count", "unknown_query_factors")
        for pts,ys,changed in packets:
            end=offset+len(pts); drawn={};union=set();observed=torch.tensor(ys)
            for name,(c,p) in layouts.items():
                ids,w=_project(guard[offset:end],c[offset:end],p[offset:end],observed)
                drawn[name]={**w,"support_answers":[x-VALUE_OFFSET for x in ids]}
                union.update(ids)
            offset=end
            ids=sorted(union); k0=len(ids)
            status="unique" if k0==1 else "ambiguous" if k0 else "contradictory"
            out.append({"status":status,"answer":ids[0]-VALUE_OFFSET if k0==1 else None,
                        "candidates":[],"diagnostics":{
                            **{key:sum(a[key] for a in drawn.values()) for key in totals},
                            "certificate":False,
                            "reason":{"unique":"singleton_learned_support",
                                      "ambiguous":"multiple_learned_query_classes",
                                      "contradictory":"empty_learned_support"}[status],
                            "enabled_outer":"conditional","outer_layouts":list(drawn),
                            "outer_layout_factors":drawn,
                            "outer_layouts_with_support":sum(bool(a["support_answers"]) for a in drawn.values()),
                            "support_class_ids":ids,"support_class_count":k0,
                            "support_answers":[x-VALUE_OFFSET for x in ids],
                            "guard_rows":GUARDS*len(drawn),"atomic_guard_rows":GUARDS,
                            "full_program_expansions":0,"heap_initial_heads":0,
                            "candidate_pair_score_upper_bound":0,
                            "model_forward_calls_per_batch":2,
                            "model_points_in_batch":n+len(outer_points),
                            "model_points_this_episode":len(pts)*(1+3*VALUE_CLASSES),
                            "inner_points_in_batch":n,"outer_points_in_batch":len(outer_points),
                            "outer_class_readouts_this_episode":len(pts)*len(drawn)*VALUE_CLASSES,
                            "outer_conditional_guards_this_episode":len(pts)*len(CONDITIONAL_OUTER)*VALUE_CLASSES,
                            "requested_k_ignored":k,
                            "demo_outputs_permuted":bool(permute_demo_outputs),
                            "changed_demo_outputs":changed}})
        return out
