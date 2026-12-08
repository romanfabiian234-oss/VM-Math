"""Offline oracle-only decomposition of binding errors vs direction/readout errors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_table_role_binding_shifts import new_template_panel
from portable_optimizer import public_model
from train_table_role_binding import ANCHORS, N, Bind, TokenBind, sample


@torch.inference_mode()
def score(npz, data):
    w, meta = public_model(npz)
    m = (TokenBind() if meta.get("architecture") == "token" else Bind()).eval()
    m.load_state_dict(w)
    r, c, x, q, y, p = data
    i = torch.arange(len(p))
    x0, x1 = x[i, p[:, 0], p[:, 2]], x[i, p[:, 1], p[:, 2]]
    exchanged = x.clone()
    exchanged[i, p[:, 0], p[:, 2]] = x1
    exchanged[i, p[:, 1], p[:, 2]] = x0

    def oracle_h(cmd):
        z = torch.where((cmd < N)[..., None], m.ids(cmd.clamp_max(N - 1)),
                        m.symbol((cmd - N).clamp(0, len(ANCHORS) - 1)))
        h = m.read(z)[1].squeeze(0)
        def logits(a,b):
            return m.answer(torch.cat((h,a[:,None],b[:,None]),1)).flatten().gt(0)
        return logits(x0,x1),logits(x1,x0)

    u,v=oracle_h(q)
    sa, sb = ANCHORS["above"], ANCHORS["below"]
    opp = torch.where(q.eq(sa),sb,torch.where(q.eq(sb),sa,q))
    xop,_=oracle_h(opp)
    a, loc = m(r,c,x,q)
    b, _ = m(r,c,exchanged,q)
    good = a.gt(0).eq(y.bool()) & b.gt(0).ne(y.bool())
    at = torch.stack([z.argmax(1).eq(p[:,j]) for j,z in enumerate(loc)]).all(0)
    oracle_good = u.eq(y.bool()) & v.ne(y.bool())
    return dict(n=len(y), paired_exact=int(good.sum()), role_argmax_all=int(at.sum()),
                oracle_paired_exact=int(oracle_good.sum()),
                oracle_repairs=int((oracle_good & ~good).sum()),
                oracle_regressions=int((~oracle_good & good).sum()),
                oracle_correct_on_both_directions_with_fixed_values=int((u.eq(y.bool()) & xop.ne(y.bool())).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    panels={"same":sample(np.random.default_rng(889031),640,4,3,"known",(0,1,2)),
            "jointly_new":sample(np.random.default_rng(889034),640,8,5,"new_keys",(3,)),
            "extra_stress":new_template_panel()}
    print(json.dumps({path.name:{k:score(path,d) for k,d in panels.items()} for path in a.weights},indent=2))
