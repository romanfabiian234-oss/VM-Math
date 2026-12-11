"""Frozen V418 factor diagnostic, independently planted oracle inputs, not model accuracy."""
import argparse, collections, json
from pathlib import Path
import torch
from itertools import permutations

from research_gsm_role_margin_v416 import atomic_json,batch,Net,panels
from research_gsm_v418_frozen_v420 import correctness,remap

def study(net, data, v):
    stats=collections.Counter()
    cases=[]
    net.eval()
    with torch.inference_mode():
        for lo in range(0,len(data),32):
            x,p,ok,truth,nums,ans=batch(data,v,range(lo,min(len(data),lo+32)))
            ptr,op=net(x,p,ok)
            for j,ns in enumerate(nums):
                y=truth[j].tolist()
                predicted_numbers=max(permutations(range(len(ns)),3),key=lambda p:sum(float(ptr[j,k,h]) for k,h in enumerate(p)))
                predicted_ops=op[j].argmax(1).tolist()
                stats['op1']+=predicted_ops[0]==y[3]
                stats['op2']+=predicted_ops[1]==y[4]
                stats['ops_both']+=predicted_ops==y[3:]
                canonical=remap(predicted_numbers,y[3:])
                stats['first_pair_given_ops']+=canonical[:2]==tuple(y[:2])
                stats['third_slot']+=predicted_numbers[2]==y[2]
                vals={}
                for name,N,O in [('frozen',predicted_numbers,predicted_ops),('numbers_oracle',y[:3],predicted_ops),
                    ('operators_oracle',predicted_numbers,y[3:]),('both_oracle',y[:3],y[3:])]:
                    a,z=correctness(remap(N,O),y,ns,ans[j])
                    stats[name+'_plans']+=a;stats[name+'_answers']+=z
                    vals[name]=[a,z]
                assert vals['both_oracle']==[1,1]
                cases.append(dict(frozen=vals['frozen'],numbers_oracle=vals['numbers_oracle'],
                     operators_oracle=vals['operators_oracle'],gold_op1=y[3],gold_op2=y[4],
                     both_operators_correct=predicted_ops==y[3:],first_operand_pair_correct=canonical[:2]==tuple(y[:2]),
                     third_slot_correct=predicted_numbers[2]==y[2]))
    return dict(stats),cases

def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','bundle','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args(); torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    bundle=Path(a.bundle);(f,d,h),v=panels(a.train,a.test)
    rec=json.loads((bundle/'train-result.json').read_text())
    if rec['vocab']!=v or len(h)!=66 or [row['steps'] for row in rec['seeds']]!=[6500,3566]:
        raise ValueError('not the intended V418 frozen cohort')
    rs=[]
    for r in rec['seeds']:
        for arm in (0,1):
            n=Net(len(v)+2)
            n.load_state_dict(torch.load(bundle/'checkpoints'/f"seed-{r['seed']}-arm-{arm}-best.pt",
                                        map_location='cpu',weights_only=True),strict=True)
            results,cases=study(n,h,v)
            rs.append(dict(seed=r['seed'],arm=arm,results=results,cases=cases))
    atomic_json(a.out,dict(route='factorial_diagnostic',test_size=len(h),rows=rs))
if __name__=='__main__':main()
