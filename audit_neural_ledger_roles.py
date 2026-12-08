"""Held matched counterfactuals: change story phrasing and question phrasing separately."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from binding_panel import FRESH, THINGS, split_words
from learned_division_selector import Ranker
from learned_neural_ledger import FIXTURE_NAMES, SignLedger, batch, score
from neural_ledger_panel import ledger_pairs, quantities, seal


def rerender(panel, *, body=False, ask=False):
    """Render equivalent fixtures for diagnoses, not extra independent tests."""
    if not (body or ask):
        return panel
    result = []
    for pair in panel:
        rendered = []
        for row in pair:
            thing, = set(split_words(row.body)).intersection(FRESH + THINGS)
            target, = set(split_words(row.ask)).intersection(FIXTURE_NAMES)
            events = []
            for (u, v), amount in zip(row.roles, quantities(row), strict=True):
                if v is None:
                    events.append(f"{u} had {amount} {thing} in stock.")
                else:
                    events.append(f"{u} gave {amount} {thing} to {v}.")
            question = (f"How many {thing} does {target} have now?",
                        f"How many {thing} did {target} receive?",
                        f"How many {thing} did {target} give away?")[row.intent]
            rendered.append(replace(row, body=" ".join(events) if body else row.body,
                                    ask=question if ask else row.ask))
        result.append(tuple(rendered))
    return result


def run(args):
    torch.set_num_threads(2)
    core = arithmetic(args.arithmetic)
    division = Ranker()
    with np.load(args.division, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta["base_sha256"] != sha256(args.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched neural arithmetic")
        division.load_state_dict({"score.weight": torch.from_numpy(z["score.weight"].copy())})
    panels = {}
    for length, seed, span in (("short", 18267, (3, 4, 5, 6)),
                               ("long", 51298, (9, 10, 11, 12))):
        held = ledger_pairs(seed, 320, span, names=True, phrases=True, structural=True)
        for key, b, q in (("both_held", False, False), ("held_body_only", False, True),
                          ("held_ask_only", True, False), ("both_standard", True, True)):
            panels[f"{length}_{key}"] = rerender(held, body=b, ask=q)
        atom_seed = seed + 3178
        matched = ledger_pairs(atom_seed, 320, span, names=True, phrases=True,
                               structural=True, matched_atoms=True)
        panels[f"{length}_new_structure_known_atoms"] = matched
        panels[f"{length}_standard_known_atoms"] = rerender(matched, body=True, ask=True)
    outputs, pair_outcomes = [], []
    for weights in args.weights:
        with np.load(weights, allow_pickle=False) as z:
            cfg = json.loads(str(z["metadata"]))
            if cfg["role_study"] not in ("control", "aux") or not cfg["canonical_names"]:
                raise ValueError("unexpected checkpoint")
            words = z["vocab"].tolist()
            net = SignLedger(len(words), True, role_heads=True)
            net.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in z.files
                                 if k not in ("metadata", "vocab")})
        for key, pairs in panels.items():
            if key.endswith("known_atoms"):
                tokens = batch([r for pair in pairs for r in pair], words, canonical_names=True)[0]
                if tokens.eq(1).any():
                    raise ValueError("out-of-vocabulary token on known-atom panel")
        net.eval()
        outcomes = {key: [] for key in panels}
        pair_outcomes.append(outcomes)
        outputs.append(dict(config=cfg, weights_sha256=sha256(weights.read_bytes()).hexdigest(),
                            metrics={k: dict(panel_sha256=seal(v), **score(
                                net, v, words, core, division, canonical_names=True,
                                diagnose=cfg["role_study"] == "aux", pair_outcomes=outcomes[k]))
                                     for k, v in panels.items()}))
    matched = {}
    if len(outputs) == 2:
        for name in panels:
            a, b = pair_outcomes[0][name], pair_outcomes[1][name]
            matched[name] = dict(first_only=sum(x and not y for x,y in zip(a,b,strict=True)),
                                 second_only=sum(y and not x for x,y in zip(a,b,strict=True)))
    return dict(runs=outputs, matched_pair_changes=matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--arithmetic", type=Path, default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division", type=Path, default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()), indent=2))
