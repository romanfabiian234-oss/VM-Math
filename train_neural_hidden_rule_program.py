"""From-scratch hidden-rule prediction with a matched program-posterior objective."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_neural_hidden_rule import (
    BATCH, NONE, VALUES, HiddenRuleModel, _integer, _json, _sha, collate, encode_row,
)

SCHEMA = "vm-hidden-rule-latent-program-v1"
ARMS = ("structured", "scalar")
FACTORS = (54, 8, 8)
PROGRAM_COUNT = FACTORS[0] * FACTORS[1] * (FACTORS[2] - 1)
AUX_WEIGHT = 0.35


class HiddenProgramModel(nn.Module):
    """Categorical factors define a posterior conditioned on distinct branch arms."""

    def __init__(self):
        super().__init__()
        self.encoder = HiddenRuleModel()
        self.scalar = self.encoder.read[-1]
        self.encoder.read = self.encoder.read[:-1]
        self.program = nn.Linear(self.scalar.in_features, sum(FACTORS))

    def forward(self, demos, outputs, valid, query):
        h = self.encoder(demos, outputs, valid, query)
        return (self.scalar(h), *self.program(h).split(FACTORS, dim=-1))


def load_model(path):
    weights, cfg = public_model(Path(path))
    if (cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS
            or cfg.get("factors") != list(FACTORS) or cfg.get("values") != list(VALUES)):
        raise ValueError("invalid neural hidden-program checkpoint")
    model = HiddenProgramModel()
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


@torch.inference_mode()
def score_row(model, public):
    """Only observed demonstrations/query are read; raw factor logits are exposed."""
    batch = collate([encode_row(public)])
    device = model.scalar.weight.device
    scalar, guard, left, right = (
        z[0].cpu() for z in model(*(v.to(device) for v in batch[:-1]))
    )
    if not all(torch.isfinite(z).all() for z in (scalar, guard, left, right)):
        raise ValueError("non-finite hidden-program logits")
    j = int(scalar.argmax())
    return dict(prediction=None if j == NONE else VALUES[j], scores=scalar.tolist(),
                guard_scores=guard.tolist(), left_scores=left.tolist(), right_scores=right.tolist())


def predict(model, public):
    return score_row(model, public)["prediction"]


def _validate_support(raw, supports):
    if len(raw) != len(supports):
        raise ValueError("missing program supports")
    data = []
    status_counts = Counter()
    for row, triples in zip(raw, supports, strict=True):
        checked = []
        for triple in triples:
            if (len(triple) != 3 or any(not _integer(v) or not 0 <= v < n
                                      for v, n in zip(triple, FACTORS, strict=True))):
                raise ValueError("program support ID out of range")
            if triple[1] == triple[2]:
                raise ValueError("program support repeats its two branch arms")
            checked.append(tuple(int(v) for v in triple))
        if len(set(checked)) != len(checked) or len(checked) > PROGRAM_COUNT:
            raise ValueError("duplicate compatible program")
        status = row["status"]
        if not checked and row["answer"] is not None:
            raise ValueError("contradictory demonstrations cannot determine an answer")
        if ("contradict" in status) != (not checked):
            raise ValueError(f"support/semantic status mismatch: {status!r}")
        status_counts[status] += 1
        data.append(tuple(sorted(checked)))
    return data, dict(sorted(status_counts.items()))


def _pack_support(supports):
    width = max(1, *(len(p) for p in supports))
    ids = np.zeros((len(supports), width, 3), dtype=np.int64)
    use = np.zeros((len(supports), width), dtype=bool)
    for j, programs in enumerate(supports):
        if programs:
            ids[j, :len(programs)] = programs
            use[j, :len(programs)] = True
    return torch.from_numpy(ids), torch.from_numpy(use)


def program_mass_loss(logits, triples, valid):
    """Mean negative log joint mass on all exact triples; ignore empty support."""
    logs = [z.log_softmax(-1) for z in logits]
    log_joint = sum(z.gather(1, triples[:, :, i]) for i, z in enumerate(logs))
    # Exclude equal arm IDs from the normalizer without enumerating programs.
    # Use stable logsumexp on the 8×8 arm pairs (rather than 1 - P(equal)).
    pair_log = logs[1][:, :, None] + logs[2][:, None, :]
    diagonal = torch.eye(FACTORS[1], dtype=torch.bool, device=pair_log.device)
    normalizer = pair_log.masked_fill(diagonal, -torch.inf).flatten(1).logsumexp(1)
    includes = valid.any(1)
    # A finite dummy avoids logsumexp(all -inf) in backward on contradictions.
    # Those rows are multiplied by zero; no dummy program is a target.
    dummy = torch.zeros_like(valid)
    dummy[:, 0] = ~includes
    log_mass = log_joint.masked_fill(~(valid | dummy), -torch.inf).logsumexp(1) - normalizer
    return -(log_mass * includes).sum() / includes.sum().clamp_min(1)


def matched_loss(outputs, labels, triples, valid, arm):
    scalar = F.cross_entropy(outputs[0], labels)
    auxiliary = program_mass_loss(outputs[1:], triples, valid)
    # Both compute the same quantity; the scalar control cannot train the extra
    # heads or encoder through that quantity. Return CE unchanged by aux value.
    objective = scalar + (AUX_WEIGHT * auxiliary if arm == "structured" else 0 * auxiliary.detach())
    return objective, scalar, auxiliary


def fit(a):
    import vm_hidden_rule_program_data as corpus
    from vm_hidden_rule_induction_data import training_rows

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c0, w0 = process_time(), perf_counter()
    raw = training_rows(a.seed, parents=a.parents)
    if len({r["parent"] for r in raw}) != a.parents or len({r["id"] for r in raw}) != len(raw):
        raise ValueError("unexpected TRAIN source inventory")
    encoded = [encode_row(row, supervised=True) for row in raw]
    cache = {}
    supports = []
    for row, enc in zip(raw, encoded, strict=True):
        key = tuple(enc[0])
        if key not in cache:
            cache[key] = tuple(corpus.support(row["demos"]))
        supports.append(cache[key])
    supports, statuses = _validate_support(raw, supports)
    if not any(supports) or all(supports):
        raise ValueError("TRAIN requires both supported and contradictory observations")

    def draw(j):
        return np.random.default_rng(np.random.SeedSequence([183731, a.seed, j])).integers(
            0, len(encoded), BATCH
        )

    order = sha256()
    for j in range(1, a.steps + 1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = HiddenProgramModel()
    coverage = dict(rows=len(raw), parents=a.parents, statuses=statuses,
                    supervised_program_rows=sum(bool(x) for x in supports),
                    maximum_support=max(map(len, supports)),
                    support_histogram=dict(sorted(Counter(map(len, supports)).items())),
                    scalar_label_histogram=dict(sorted(Counter(row[2] for row in encoded).items())))
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, steps=a.steps, threads=a.threads,
               factors=list(FACTORS), values=list(VALUES), lr=.003, weight_decay=.01,
               auxiliary_weight=AUX_WEIGHT, joint_support="distinct branch arms",
               batch_size=BATCH, coverage=coverage,
               data_sha256=_sha(_json(raw)), input_sha256=_sha(_json([r[:2] for r in encoded])),
               targets_sha256=_sha(_json([r[2] for r in encoded])),
               support_sha256=_sha(_json(supports)), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               generator_sha256=_sha(Path(__file__).with_name("vm_hidden_rule_induction_data.py").read_bytes()),
               support_generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               encoder_sha256=_sha(Path(__file__).with_name("train_neural_hidden_rule.py").read_bytes()),
               initial_sha256=_sha(b"".join(p.detach().numpy().tobytes() for p in model.state_dict().values())),
               parameters=sum(p.numel() for p in model.parameters()))
    # Convert histogram keys before serializing to preserve the contract exactly.
    cfg = json.loads(_json(cfg))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if a.resume:
        prior = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prior["contract"] != cfg or not 0 < prior["step"] <= a.steps:
            raise ValueError("changed hidden-program fit contract")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        start, history = prior["step"], prior["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu = sum(item["segment_cpu"] for item in history)
    prior_wall = sum(item["segment_wall"] for item in history)
    c, w = c0, w0
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        batch = collate([encoded[i] for i in idx])
        triples, valid = _pack_support([supports[i] for i in idx])
        outputs = model(*batch[:-1])
        loss, ce, auxiliary = matched_loss(outputs, batch[-1], triples, valid, a.arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Clip common and head gradients separately: program-head magnitude
        # must not indirectly shrink otherwise equal scalar-head updates.
        nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.)
        nn.utils.clip_grad_norm_(model.scalar.parameters(), 1.)
        nn.utils.clip_grad_norm_(model.program.parameters(), 1.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            now_c, now_w = process_time(), perf_counter()
            hit = outputs[0].argmax(-1) == batch[-1]
            accept = batch[-1] != NONE
            history.append(dict(step=j, loss=float(loss.detach()), scalar_ce=float(ce.detach()),
                                program_nll=float(auxiliary.detach()), exact=int(hit.sum()),
                                total=len(hit), value_exact=int((hit & accept).sum()),
                                value_rows=int(accept.sum()), abstain_exact=int((hit & ~accept).sum()),
                                abstain_rows=int((~accept).sum()), segment_cpu=now_c-c,
                                segment_wall=now_w-w))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c, w = now_c, now_w
    weight = a.out / "weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(weight)
    result = dict(config=cfg, results=cfg["coverage"], steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), cpu_seconds=prior_cpu+process_time()-c0,
                  wall_seconds=prior_wall+perf_counter()-w0,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp = a.out / "result.tmp"
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out / "result.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(37, 83), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--parents", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 1200:
        parser.error("bounded hidden-program TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
