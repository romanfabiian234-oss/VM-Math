"""Matched indexed versus hashed lexical IDs, using identical true WordNet edges."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import dump,public_model,restore

from train_wordnet_relation_v68 import BATCH, _json, _sha, _metrics, draw_rows, pair_units, prepare

SCHEMA="vm-wordnet-indexed-v70"
ARMS=("indexed","hashed")
TRAIN_PARENTS=5000
DEV_PARENTS=500
PIN="e1f633b0a93758cae34ea27c44c4dad310a8af2467b155f99dd6673af697e875"


def index_digest(index):
    return _sha(_json(sorted(index.items())))


def load_index(source,seed,*,expected_sha256=None):
    """Recreate the exact mapping locally; no raw lemma table in artifacts."""
    from vm_wordnet_relation_data_v68 import training_rows
    from neural_wordnet_indexed_v70 import build_word_index

    if _sha(Path(source).read_bytes())!=PIN:
        raise ValueError("expected exact V68 Open English WordNet source")
    raw=training_rows(seed,parents=TRAIN_PARENTS,source=Path(source))
    known={r[k] for r in raw for k in ("left","right")}
    index=build_word_index(sorted(known))
    if expected_sha256 is not None and index_digest(index)!=expected_sha256:
        raise ValueError("reconstructed lexical ID mapping digest differs")
    return index


def mapping_receipt(index,dev_lemmas):
    from neural_wordnet_indexed_v70 import collate_words

    result={}
    lemmas=sorted(index)
    if not lemmas:
        raise ValueError("empty known lexical mapping")
    for arm in ARMS:
        counts=Counter()
        geometry=sha256()
        for j in range(0,len(lemmas),128):
            b=collate_words(lemmas[j:j+128],index,arm=arm)
            geometry.update(b["char_ids"].numpy().astype("<i8",copy=False).tobytes())
            geometry.update(b["token_mask"].numpy().tobytes())
            active=b["word_ids"][b["token_mask"]].tolist()
            if len(active)!=len(lemmas[j:j+128]) or any(v<=0 for v in active):
                raise ValueError("known endpoint lost or fractured in ID mapping")
            counts.update(active)
        unknown_known=0
        raw=sorted(dev_lemmas)
        for j in range(0,len(raw),128):
            b=collate_words(raw[j:j+128],index,arm=arm)
            geometry.update(b["char_ids"].numpy().astype("<i8",copy=False).tobytes())
            geometry.update(b["token_mask"].numpy().tobytes())
            unknown_known+=int((b["token_mask"]&(b["word_ids"]!=0)).sum())
        if unknown_known or (arm=="indexed" and any(v!=1 for v in counts.values())):
            raise ValueError("OOV masking or unique IDs violated")
        result[arm]=dict(known_words=len(lemmas), occupied_ids=len(counts),
                         collided_ids=sum(v>1 for v in counts.values()),
                         words_sharing_id=sum(v for v in counts.values() if v>1),
                         excess_assignments=len(lemmas)-len(counts), largest_id_group=max(counts.values()),
                         dev_words=len(raw),dev_nonzero_word_ids=unknown_known,
                         counts_sha256=_sha(_json(sorted(counts.items()))),
                         unchanged_character_and_mask_sha256=geometry.hexdigest())
    if result["indexed"]["unchanged_character_and_mask_sha256"]!=result["hashed"]["unchanged_character_and_mask_sha256"]:
        raise ValueError("character inputs or token masking differ from matched control")
    return result


def load_model(path):
    from neural_wordnet_indexed_v70 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid lexical checkpoint")
    m=Model(cfg["arm"])
    m.load_state_dict(weights,strict=True)
    return m.eval(),cfg


def _metrics(z,y):
    if z.shape!=y.shape or z.ndim!=1 or not torch.isfinite(z).all():
        raise ValueError("invalid relation logits")
    is_pos=y.bool()
    hit=(z>0)==is_pos
    return dict(exact=int(hit.sum()),total=len(y),positive_exact=int((hit&is_pos).sum()),
                positive_total=int(is_pos.sum()),negative_exact=int((hit&~is_pos).sum()),
                negative_total=int((~is_pos).sum()))


@torch.inference_mode()
def dev_evidence(model,rows,index,arm,collate):
    model.eval()
    result=Counter();nll=0.
    for start in range(0,len(rows),BATCH):
        block=rows[start:start+BATCH]
        pred=model(**collate([p for p,y in block],index,arm=arm))
        gold=pred.new_tensor([y for _,y in block])
        result.update(_metrics(pred,gold))
        nll+=float(F.binary_cross_entropy_with_logits(pred,gold,reduction="sum"))
    return dict(**result,nll=nll/len(rows),scored_once_after_fit=True)


def fit(a):
    from neural_wordnet_indexed_v70 import Model,collate,build_word_index
    import vm_wordnet_relation_data_v68 as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0,wall0=process_time(),perf_counter()
    pinned=_sha(a.source.read_bytes())
    if pinned!=PIN:
        raise ValueError("expected pinned Open English WordNet 2024 gzip artifact")
    train_raw=list(corpus.training_rows(a.seed,parents=TRAIN_PARENTS,source=a.source))
    dev_raw=list(corpus.development_rows(a.seed,parents=DEV_PARENTS,source=a.source))
    train,dev,known_lemmas,coverage=prepare(train_raw,dev_raw)
    if coverage["word_overlap"]!=0:
        raise ValueError("expected word-disjoint train/dev source split")
    pool=pair_units(train_raw,train)
    dev_pool=pair_units(dev_raw,dev)
    if len(pool)!=TRAIN_PARENTS or len(dev_pool)!=DEV_PARENTS:
        raise ValueError("changed exact V68 train/dev parent counts")
    index=build_word_index(sorted(known_lemmas))
    dev_lemmas={w for pair,_ in dev for w in pair}
    coverage.update(train_parents=len(pool),dev_parents=len(dev_pool),
                    tokenizer_known_count=len(index),word_index_sha256=index_digest(index),
                    mapping=mapping_receipt(index,dev_lemmas))
    order,truth_order=sha256(),sha256()
    for step in range(1,a.steps+1):
        idx=draw_rows(pool,a.seed,step)
        y=np.asarray([train[i][1] for i in idx],dtype=np.uint8)
        if int(y.sum())!=BATCH//2:
            raise ValueError("class-balanced minibatch contract violated")
        order.update(idx.astype("<i8",copy=False).tobytes())
        truth_order.update(y.tobytes())
    old_orders={37:"af58630e02e9dbb8e5de55f090dfb20b90be139d5032be17d6771e67c515a71b",
                83:"21a5199c2fe9283d0a2a38f633139e749a5c76fa9ee7a7dca2669a51d317604a"}
    if a.steps==800 and order.hexdigest()!=old_orders[a.seed]:
        raise ValueError("exact V68 ordered draw receipt changed")
    torch.manual_seed(a.seed)
    model=Model(a.arm)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             lr=.003,weight_decay=.01,batch_size=BATCH,coverage=coverage,
             source_sha256=pinned,
             source_attribution={"name":"Open English WordNet 2024","release":corpus.SOURCE_RELEASE,
                                 "source":corpus.SOURCE_URL,"authors":corpus.AUTHORSHIP,
                                 "license":"CC BY 4.0","license_url":corpus.LICENSE,
                                 "changes":"filtered and sampled positives and native-edge-absent negatives"},
             source_distribution="raw resource, endpoints and generated pair rows remain local",
             negative_scope="absence of native annotated edge, not proof of semantic incompatibility",
             train_parents=TRAIN_PARENTS,dev_parents=DEV_PARENTS,
             draw_sha256=order.hexdigest(),true_label_schedule_sha256=truth_order.hexdigest(),
             training_label="true verified shared-synset labels in both arms",
             word_id_treatment="exact lexical-sort index vs hashed 2047 usable buckets; identical known/unknown mask",
             mapping_artifact="reconstruct mapping locally with load_index and saved SHA; raw lemma table not distributed",
             draw_reference_sha256=_sha(Path(__file__).with_name("train_wordnet_relation_v68.py").read_bytes()),
             dev_scope="canonical pair and lemma disjoint, not proven synset disjoint; frozen post-fit metrics only",
             generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_wordnet_indexed_v70.py").read_bytes()),
             code_sha256=_sha(Path(__file__).read_bytes()),
             initial_sha256=_sha(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())),
             parameters=sum(v.numel() for v in model.parameters()))
    cfg=json.loads(_json(cfg))  # exact conformance after portable metadata recovery
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    native=a.out/"resume.pt";weights=a.out/"weights.npz";portable=a.out/"optimizer.npz"
    if a.resume:
        if not native.exists():
            restore(weights,portable,native)
        old=torch.load(native,map_location="cpu",weights_only=True)
        if old["contract"]!=cfg or not 0<old["step"]<=a.steps:
            raise ValueError("changed lexical fit contract")
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["rng"])
        start,history=old["step"],old["history"]
        past=list(range(100,start+1,100))
        if start==a.steps and start not in past:
            past.append(start)
        if [r["step"] for r in history]!=past:
            raise ValueError("incomplete resumed lexical checkpoint schedule")
    else:
        if native.exists() or weights.exists() or portable.exists():
            raise FileExistsError("training directory already contains V68 artifacts")
        start,history=0,[]
    cpu_prior=sum(r["cpu"] for r in history);wall_prior=sum(r["wall"] for r in history)
    c,w=cpu0,wall0
    for step in range(start+1,a.steps+1):
        idx=draw_rows(pool,a.seed,step)
        raw=[train[i] for i in idx]
        labels=np.asarray([y for _,y in raw],dtype=np.uint8)
        z=model(**collate([p for p,_ in raw],index,arm=a.arm))
        ys=z.new_tensor(labels)
        if z.shape!=ys.shape or not torch.isfinite(z).all():
            raise ValueError("invalid lexical forward")
        loss=F.binary_cross_entropy_with_logits(z,ys)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            nc,nw=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),true_edge=_metrics(z.detach(),ys),
                                cpu=nc-c,wall=nw-w))
            save(native,dict(step=step,contract=cfg,history=history,model=model.state_dict(),
                             optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
            c,w=nc,nw
    if [r["step"] for r in history]!=sorted(set(range(100,a.steps+1,100))|{a.steps}):
        raise RuntimeError("native lexical checkpoint schedule incomplete")
    temp=weights.with_suffix(".tmp")
    if not weights.exists() or start<a.steps:
        with temp.open("wb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
        temp.replace(weights)
    draft=a.out/"optimizer.pending.npz";draft.unlink(missing_ok=True)
    dump(native,weights,draft);draft.replace(portable)
    dev_result=dev_evidence(model,dev,index,a.arm,collate)
    result=dict(config=cfg,results=dev_result,steps=a.steps,starting_step=start,history=history,
                cpu_seconds=cpu_prior+process_time()-cpu0,wall_seconds=wall_prior+perf_counter()-wall0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_bytes=weights.stat().st_size,weights_sha256=_sha(weights.read_bytes()),
                native_bytes=native.stat().st_size,native_sha256=_sha(native.read_bytes()),
                optimizer_bytes=portable.stat().st_size,optimizer_sha256=_sha(portable.read_bytes()))
    temp=a.out/"result.tmp";temp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=800:
        p.error("bounded lexical experiment")
    print(json.dumps(fit(a),sort_keys=True,indent=2,allow_nan=False))
