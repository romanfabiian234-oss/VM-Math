"""Separate frozen table role binding shifts and test row/column equivariance."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from train_table_role_binding import ANCHORS, Bind, TokenBind, measure, sample
from portable_optimizer import public_model


@torch.inference_mode()
def audit(model, data):
    r, c, x, q, y, p = data
    i = torch.arange(len(p))
    a, b = (i, p[:, 0], p[:, 2]), (i, p[:, 1], p[:, 2])
    if x[a].eq(x[b]).any():
        raise ValueError("counterfactual contains unchanged comparison")
    swapped = x.clone()
    swapped[a], swapped[b] = x[b], x[a]
    s, roles = model(r, c, x, q)
    t, _ = model(r, c, swapped, q)
    pair = s.gt(0).eq(y.bool()) & t.gt(0).ne(y.bool())
    binding = torch.stack([v.argmax(1).eq(p[:, j]) for j, v in enumerate(roles)]).all(0)
    pr, pc = torch.arange(r.shape[1]).roll(1), torch.arange(c.shape[1] - 1, -1, -1)
    z, shuffled_roles = model(r[:, pr], c[:, pc], x[:, pr][:, :, pc], q)
    v, _ = model(r[:, pr], c[:, pc], swapped[:, pr][:, :, pc], q)
    return dict(**measure(model, data), paired_correct_with_all_roles=int((pair & binding).sum()),
                paired_correct_without_all_roles=int((pair & ~binding).sum()),
                original_label_changes_on_permutation=int(z.gt(0).ne(s.gt(0)).sum()),
                counterfactual_label_changes_on_permutation=int(v.gt(0).ne(t.gt(0)).sum()),
                role_argmax_changes_on_permutation=[int(axis[shuffle.argmax(1)].ne(base.argmax(1)).sum())
                    for axis, shuffle, base in zip((pr, pr, pc), shuffled_roles, roles)],
                max_permuted_score_delta=float(torch.maximum((s-z).abs().amax(), (t-v).abs().amax())))


def new_template_panel():
    r,c,x,source,y,p=sample(np.random.default_rng(879121),640,8,5,"new_keys",(3,))
    i=torch.arange(len(p))
    def marker(name):
        return torch.full_like(i,ANCHORS[name])
    q=torch.stack((r[i,p[:,0]],source[:,5],r[i,p[:,1]],marker("is"),
                   marker("for"),c[i,p[:,2]],marker("at")),dim=1)
    return r,c,x,q,y,p


def run(paths, extended=False):
    torch.set_num_threads(2)
    models = {}
    for path in paths:
        state, meta = public_model(path)
        model = TokenBind() if meta.get("architecture")=="token" else Bind()
        model.load_state_dict(state)
        models[f"{meta['seed']}-{meta['arm']}"+("-token" if meta.get("architecture")=="token" else "")] = model.eval()
    out = {}
    for j, (keys, syntax, size) in enumerate(product(("known", "new_keys"), ("known", "new"), ("small", "large"))):
        dims = (4, 3) if size == "small" else (8, 5)
        data = sample(np.random.default_rng(718000 + j), 640, *dims, keys,
                      (0, 1, 2) if syntax == "known" else (3,))
        out[f"{keys}:{syntax}:{size}"] = dict(panel_sha256=sha256(b"".join(v.numpy().tobytes() for v in data)).hexdigest(),
                                            arms={k: audit(m, data) for k, m in models.items()})
    if extended:
        data=new_template_panel()
        out["new_keys:new_stress:large"]=dict(
            panel_sha256=sha256(b"".join(v.numpy().tobytes() for v in data)).hexdigest(),
            arms={k:audit(m,data) for k,m in models.items()})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--extended",action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.weights,a.extended), indent=2, allow_nan=False))
