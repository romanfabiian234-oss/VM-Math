"""Matched soft event-attended vs global operation readout on expanded TRAIN."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn

from learned_arithmetic_chain import save
from portable_optimizer import public_model

from neural_transfer_story import Model as BaseModel
from train_neural_transfer_story import BATCH_SIZE, _json, _public, _sha, _stats_loss, _target

SCHEMA = "vm-neural-transfer-story-relational-v2"
ARMS = ("attended", "global")


class Model(BaseModel):
    """Only the readout site of the two existing 3-way operator heads changes."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown operation pairing")
        super().__init__(arm="relational")
        self.readout_arm = arm

    def forward(self, tokens, token_mask, num_pos, num_mask, segment,
                question_mask, question_equal):
        # Same upstream computation as the original relational encoder.
        emb = self.embedding(tokens)
        qweight = question_mask.to(emb.dtype)
        question = (emb * qweight[..., None]).sum(1) / qweight.sum(1, keepdim=True).clamp_min(1)
        same = (segment[..., None] == segment[:, None, :]) & token_mask[:, None, :]
        sw = same.to(emb.dtype)
        clause = torch.bmm(sw, emb) / sw.sum(-1, keepdim=True).clamp_min(1)
        features = torch.cat((emb, clause, question[:, None, :].expand_as(emb),
                              question_equal[..., None].to(emb.dtype), qweight[..., None]), -1)
        value = self.compose(features).tanh()
        lengths = token_mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(value, lengths, batch_first=True,
                                                  enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        latent, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True,
                                                     total_length=tokens.shape[1])
        weights = token_mask.to(latent.dtype)
        summary = (latent * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
        nums = latent.gather(1, num_pos[..., None].expand(-1, -1, latent.shape[-1]))
        pointers = self.pointer(nums).masked_fill(~num_mask[..., None], -1e9)
        global_ops = self.operator(summary).reshape(len(tokens), 2, 3)
        # The same heads read soft event-specific reductions. With no visible
        # numeral, use an all-zero local vector rather than a padded position.
        attention = pointers[..., 1:].transpose(1, 2).softmax(-1)
        attention = attention * num_mask[:, None, :].to(attention.dtype)
        event = torch.bmm(attention, nums)
        op_weight = self.operator.weight.reshape(2, 3, -1)
        op_bias = self.operator.bias.reshape(2, 3)
        local_ops = torch.einsum("bed,ecd->bec", event, op_weight) + op_bias[None]
        use_local = float(self.readout_arm == "attended")
        ops = (1 - use_local) * global_ops + use_local * local_ops
        return {"initial": pointers[..., 0], "event1": pointers[..., 1],
                "event2": pointers[..., 2], "op1": ops[:, 0], "op2": ops[:, 1],
                "answerable": self.support(summary)}


def load_model(path):
    weights, cfg = public_model(Path(path))
    if cfg.get("schema") != SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid neural transfer story checkpoint")
    model = Model(cfg["arm"])
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg


def fit(a):
    from neural_transfer_story import collate
    import vm_neural_transfer_story_expanded_data as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0, wall0 = process_time(), perf_counter()
    raw = list(corpus.training_rows(a.seed, parents=a.parents))
    if len({r["id"] for r in raw}) != len(raw) or len({r["parent"] for r in raw}) != a.parents:
        raise ValueError("unexpected TRAIN parent/ID inventory")
    texts = [_public(r) for r in raw]
    targets = torch.tensor([_target(r) for r in raw], dtype=torch.long)
    classes = Counter(targets[:, 0].tolist())
    if set(classes) != {0, 1}:
        raise ValueError("expected both supported and true refusal TRAIN labels")

    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([341919, a.seed, step])).integers(
            0, len(raw), BATCH_SIZE
        )

    order = sha256()
    for j in range(1, a.steps + 1):
        order.update(draw(j).astype("<i8", copy=False).tobytes())
    torch.manual_seed(a.seed)
    model = Model(a.arm)
    coverage = dict(rows=len(raw), parents=a.parents, supported=classes[1], refusal=classes[0],
                    step_operations={str(k): v for k, v in
                                     sorted(Counter(targets[:, -2:][targets[:, 0].bool()].flatten().tolist()).items())})
    cfg = dict(schema=SCHEMA, arm=a.arm, seed=a.seed, parents=a.parents, steps=a.steps,
               threads=a.threads, lr=.003, weight_decay=.01, batch_size=BATCH_SIZE,
               coverage=coverage, data_sha256=_sha(_json(raw)), input_sha256=_sha(_json(texts)),
               targets_sha256=_sha(targets.numpy().astype("<i8").tobytes()), order_sha256=order.hexdigest(),
               code_sha256=_sha(Path(__file__).read_bytes()),
               runtime_sha256=_sha(Path(__file__).with_name("neural_transfer_story.py").read_bytes()),
               loss_sha256=_sha(Path(__file__).with_name("train_neural_transfer_story.py").read_bytes()),
               generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
               initial_sha256=_sha(b"".join(x.detach().numpy().tobytes() for x in model.state_dict().values())),
               parameters=sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if a.resume:
        prev = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prev["contract"] != cfg or not 0 < prev["step"] <= a.steps:
            raise ValueError("changed neural transfer story fit contract")
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        start, history = prev["step"], prev["history"]
        if "rng" in prev:
            torch.set_rng_state(prev["rng"])
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start, history = 0, []
    prior_cpu = sum(item["segment_cpu"] for item in history)
    prior_wall = sum(item["segment_wall"] for item in history)
    c, w = cpu0, wall0
    for j in range(start + 1, a.steps + 1):
        idx = draw(j)
        batch = collate([texts[i] for i in idx])
        loss, valid, pointer, operation, decision, plan, eligible, accept = _stats_loss(
            model(**batch), targets[idx]
        )
        if not torch.isfinite(loss):
            raise ValueError("non-finite plan training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if j % 100 == 0 or j == a.steps:
            ct, cw = process_time(), perf_counter()
            history.append(dict(step=j, loss=float(loss.detach()), answerable_loss=float(valid.detach()),
                                pointer_loss=float(pointer.detach()), op_loss=float(operation.detach()),
                                eligibility_exact=int(decision.sum()), eligibility_total=len(decision),
                                plan_exact=int(plan.sum()), plan_accepted_exact=int((plan & accept).sum()),
                                plan_total=int(eligible.sum()), segment_cpu=ct-c, segment_wall=cw-w))
            save(checkpoint, dict(step=j, model=model.state_dict(), optimizer=opt.state_dict(),
                                  rng=torch.get_rng_state(), history=history, contract=cfg))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            c, w = ct, cw
    weight = a.out / "weights.npz"
    tmp = weight.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(cfg, sort_keys=True)),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(weight)
    result = dict(config=cfg, results=coverage, steps=a.steps, starting_step=start, history=history,
                  weights_sha256=_sha(weight.read_bytes()), cpu_seconds=prior_cpu+process_time()-cpu0,
                  wall_seconds=prior_wall+perf_counter()-wall0,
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
    if not 8 <= args.parents <= 512 or not 1 <= args.steps <= 1600:
        parser.error("bounded neural transfer story TRAIN fit")
    print(json.dumps(fit(args), indent=2, allow_nan=False))
