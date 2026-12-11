"""Measure answer-blind candidate fragility with frozen numeral-masked V418 logits."""
import argparse,collections,hashlib,json,random
from itertools import permutations,product
from pathlib import Path
import torch
from research_gsm_role_margin_v416 import Net,batch,panels,atomic_json
from research_gsm_semantic_equiv_v441 import expression,run

def values(ns,plan,maker):
    variants=[]
    refs={tuple(ns)}
    for _ in range(500):
        q=tuple(maker.sample(range(2,121),k=len(ns)))
        if q in refs:continue
        a=run(plan,q)
        if a is None or a<0 or a==run(plan,ns):continue
        refs.add(q);variants.append(q)
        if len(variants)>=24:break
    return variants
def make_panel(rows):
    result=[]
    for i,(text,tr,ns,ans) in enumerate(rows):
        assert run(tr,ns)==ans
        t=int(hashlib.sha256(" ".join(text).encode()).hexdigest()[:14],16)
        result.append(values(ns,tr,random.Random(t+4441)))
    return result
def eval_run(net,rows,v,panels):
    m=collections.Counter()
    net.eval()
    with torch.inference_mode():
        for lo in range(0,len(rows),32):
            hi=min(lo+32,len(rows))
            x,p,ok,y,nums,answers=batch(rows,v,range(lo,hi))
            ptr,op=net(x,p,ok);ptr=ptr.tolist();op=op.tolist()
            for i,ns in enumerate(nums):
                gold=tuple(y[i].tolist());sym=expression(gold)
                rv=panels[lo+i]
                # Rank plans without using quantities or known outcome, then apply
                # each instance's execution constraint. Only the panel builder
                # uses the verified gold to retain its explicitly scoped domain.
                plans=sorted(((x+o) for x,o in product(permutations(range(len(ns)),3),product(range(4),repeat=2))),
                    key=lambda r:sum(ptr[i][k][r[k]] for k in range(3))+op[i][0][r[3]]+op[i][1][r[4]],reverse=True)
                def decide(ns):return next(z for z in plans if run(z,ns) is not None)
                orig=expression(decide(ns))
                ee=[expression(decide(q)) for q in rv]
                m["roots"]+=1;m["variants"]+=len(ee);m["roots_any_variant"]+=bool(ee)
                m["roots_any_symbolic_flip"]+=any(r!=orig for r in ee)
                m["symbolic_flips"]+=sum(r!=orig for r in ee)
                m["original_correct"]+=orig==sym;m["variant_correct"]+=sum(r==sym for r in ee)
                m["original_correct_lost_at_least_once"]+=orig==sym and any(r!=sym for r in ee)
                m["original_incorrect_new_hit_at_least_once"]+=orig!=sym and any(r==sym for r in ee)
    return dict(m)
def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','bundle','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    (T,D,H),v=panels(a.train,a.test)
    b=Path(a.bundle);rec=json.loads((b/'train-result.json').read_text())
    assert v==rec['vocab'] and len(H)==66 and [r['steps'] for r in rec['seeds']]==[6500,3566]
    P=make_panel(H);rs=[]
    for r in rec['seeds']:
        for arm in (0,1):
            n=Net(len(v)+2)
            n.load_state_dict(torch.load(b/'checkpoints'/f"seed-{r['seed']}-arm-{arm}-best.pt",weights_only=True,map_location='cpu'),strict=True)
            rs.append(dict(seed=r['seed'],arm=arm,results=eval_run(n,H,v,P)))
    atomic_json(a.out,dict(route='symbolic_stability_under_numeric_slot_variants',rows=rs,diagnostic=len(H),
        caveat='Mathematical grammar stress only; random magnitudes may alter the truth or units of a natural problem. Selector uses actual values only to test execution; generation was conditioned on gold legality. Not a human paraphrase score.'))
if __name__=='__main__':main()
