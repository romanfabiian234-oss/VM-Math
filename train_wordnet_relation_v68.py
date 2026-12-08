"""Scratch lexical shared-synset relation, with a matched shuffled-label control."""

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

SCHEMA="vm-wordnet-shared-synset-v68"
ARMS=("true","shuffled")
BATCH=32


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(x):
    return sha256(x).hexdigest()


def _normal(word):
    if not isinstance(word,str) or not word.strip():
        raise ValueError("empty lexical endpoint")
    return " ".join(word.strip().lower().replace("_"," ").split())


def _record(row):
    a,b=(_normal(row[k]) for k in ("left","right"))
    label=row["label"]
    if a==b or type(label) not in (bool,int) or label not in (0,1):
        raise ValueError("invalid lexical edge example")
    return tuple(sorted((a,b))),int(label)


def prepare(train,dev):
    seen={}
    output=[]
    for name,raw in (("train",train),("dev",dev)):
        current=[]
        for row in raw:
            pair,y=_record(row)
            if pair in seen:
                raise ValueError(f"duplicate or overlapping canonical lexical pair: {seen[pair]} / {name}")
            seen[pair]=name
            current.append((pair,y))
        if len(subsets(current)[0])==0 or len(subsets(current)[1])==0:
            raise ValueError(f"expected both binary classes in {name}")
        output.append(current)
    p,q=output
    known={s for pair,_ in p for s in pair}
    dev_vocab={s for pair,_ in q for s in pair}
    return p,q,known,dict(
        train_pair_count=len(p),dev_pair_count=len(q),canonical_pair_overlap=0,
        train_word_count=len(known),dev_word_count=len(dev_vocab),word_overlap=len(known&dev_vocab),
        train_classes={str(k):v for k,v in sorted(Counter(y for _,y in p).items())},
        dev_classes={str(k):v for k,v in sorted(Counter(y for _,y in q).items())},
        train_pairs_sha256=_sha(_json(p)),dev_pairs_sha256=_sha(_json(q)),
        known_words_sha256=_sha(_json(sorted(known))))


def subsets(rows):
    return {y:np.asarray([j for j,(_,outcome) in enumerate(rows) if outcome==y],dtype=np.int64) for y in (0,1)}


def pair_units(raw,rows):
    """One positive and one negative with the same POS/anchor parent."""
    groups={}
    for i,r in enumerate(raw):
        groups.setdefault(r["parent"],[]).append(i)
    table=[]
    for rc in groups.values():
        if (len(rc)!=2 or {rows[i][1] for i in rc}!={0,1}
                or raw[rc[0]]["pos"]!=raw[rc[1]]["pos"]
                or not set(rows[rc[0]][0])&set(rows[rc[1]][0])):
            raise ValueError("not a complete anchor-matched lexical contrast pair")
        table.append(rc)
    return np.asarray(table,dtype=np.int64)


def draw_rows(units,seed,step):
    rng=np.random.default_rng(np.random.SeedSequence([681301,seed,step]))
    choice=rng.choice(len(units),BATCH//2,replace=len(units)<BATCH//2)
    table=units[choice].copy()
    # Shuffle parent pairs as well as each pair's presentation order.
    reverse=rng.integers(0,2,size=len(table),dtype=np.int64).astype(bool)
    table[reverse]=table[reverse][:,::-1]
    return table.flatten()


def shuffled_labels(labels,seed,step):
    """Within-pair random permutation preserves every anchor/POS class count."""
    y=np.asarray(labels,dtype=np.uint8).reshape(-1,2)
    if len(y)==0 or not (y.sum(1)==1).all():
        raise ValueError("expected one positive per matched anchor pair")
    rng=np.random.default_rng(np.random.SeedSequence([684707,seed,step]))
    flip=rng.integers(0,2,size=len(y)).astype(bool)
    if not flip.any():
        flip[0]=True
    perm=y.copy()
    perm[flip]=perm[flip][:,::-1]
    return perm.flatten()


def load_model(path):
    from neural_wordnet_relation_v68 import Model

    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid lexical checkpoint")
    m=Model(use_chars=True)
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
def dev_evidence(model,rows,known,collate):
    model.eval()
    result=Counter();nll=0.
    for start in range(0,len(rows),BATCH):
        block=rows[start:start+BATCH]
        pred=model(**collate([p for p,y in block],known_words=known))
        gold=pred.new_tensor([y for _,y in block])
        result.update(_metrics(pred,gold))
        nll+=float(F.binary_cross_entropy_with_logits(pred,gold,reduction="sum"))
    return dict(**result,nll=nll/len(rows),scored_once_after_fit=True)


def fit(a):
    from neural_wordnet_relation_v68 import Model,collate,known_token_set
    import vm_wordnet_relation_data_v68 as corpus

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu0,wall0=process_time(),perf_counter()
    pinned=_sha(a.source.read_bytes())
    if pinned!="e1f633b0a93758cae34ea27c44c4dad310a8af2467b155f99dd6673af697e875":
        raise ValueError("expected pinned Open English WordNet 2024 gzip artifact")
    train_raw=list(corpus.training_rows(a.seed,parents=a.train_parents,source=a.source))
    dev_raw=list(corpus.development_rows(a.seed,parents=a.dev_parents,source=a.source))
    train,dev,known_lemmas,coverage=prepare(train_raw,dev_raw)
    if coverage["word_overlap"]!=0:
        raise ValueError("expected word-disjoint train/dev source split")
    pool=pair_units(train_raw,train)
    dev_pool=pair_units(dev_raw,dev)
    known=known_token_set(sorted(known_lemmas))
    coverage.update(train_parents=len(pool),dev_parents=len(dev_pool),
                    tokenizer_known_count=len(known),
                    tokenizer_known_sha256=_sha(_json(sorted(known))))
    order,truth_order,shuffled_order=sha256(),sha256(),sha256()
    flips=0
    for step in range(1,a.steps+1):
        idx=draw_rows(pool,a.seed,step)
        y=np.asarray([train[i][1] for i in idx],dtype=np.uint8)
        fake=shuffled_labels(y,a.seed,step)
        if int(y.sum())!=BATCH//2 or int(fake.sum())!=BATCH//2:
            raise ValueError("class-balanced minibatch contract violated")
        order.update(idx.astype("<i8",copy=False).tobytes())
        truth_order.update(y.tobytes());shuffled_order.update(fake.tobytes())
        flips+=int((fake!=y).sum())
    torch.manual_seed(a.seed)
    model=Model(use_chars=True)
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,
             lr=.003,weight_decay=.01,batch_size=BATCH,coverage=coverage,
             source_sha256=pinned,
             source_attribution={"name":"Open English WordNet 2024","release":corpus.SOURCE_RELEASE,
                                 "source":corpus.SOURCE_URL,"authors":corpus.AUTHORSHIP,
                                 "license":"CC BY 4.0","license_url":corpus.LICENSE,
                                 "changes":"filtered and sampled positives and native-edge-absent negatives"},
             source_distribution="raw resource, endpoints and generated pair rows remain local",
             negative_scope="absence of native annotated edge, not proof of semantic incompatibility",
             train_parents=a.train_parents,dev_parents=a.dev_parents,
             draw_sha256=order.hexdigest(),true_label_schedule_sha256=truth_order.hexdigest(),
             shuffled_label_schedule_sha256=shuffled_order.hexdigest(),control_labels_changed=flips,
             training_label="same verified shared-synset edge both arms; control label attachment permuted within matched anchor/POS pair",
             dev_scope="canonical pair and lemma disjoint, not proven synset disjoint; frozen post-fit metrics only",
             generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
             architecture_sha256=_sha(Path(__file__).with_name("neural_wordnet_relation_v68.py").read_bytes()),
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
        target=labels if a.arm=="true" else shuffled_labels(labels,a.seed,step)
        z=model(**collate([p for p,_ in raw],known_words=known))
        yt,ys=z.new_tensor(target),z.new_tensor(labels)
        if z.shape!=ys.shape or not torch.isfinite(z).all():
            raise ValueError("invalid lexical forward")
        loss=F.binary_cross_entropy_with_logits(z,yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            nc,nw=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),true_edge=_metrics(z.detach(),ys),
                                fitted_label=_metrics(z.detach(),yt),cpu=nc-c,wall=nw-w))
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
    dev_result=dev_evidence(model,dev,known,collate)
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
    p.add_argument("--train-parents",type=int,default=5000)
    p.add_argument("--dev-parents",type=int,default=500)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=1000 or not 16<=a.train_parents<=10000 or not 16<=a.dev_parents<=1000:
        p.error("bounded lexical experiment")
    print(json.dumps(fit(a),sort_keys=True,indent=2,allow_nan=False))
