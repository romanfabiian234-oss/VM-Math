"""Batch compatible operations without changing the trained arithmetic."""
from fractions import Fraction as Q
import torch

from audit_neural_plan_execution import NEURAL_OPERATION
from learned_division_selector import run_digits,text
from learned_neural_product import product,digits


@torch.no_grad()
def step_all(neural,division,ops,*,wide=True):
    out=[None]*len(ops)
    choices={}
    for i,(k,a,b) in enumerate(ops):
        if a.denominator!=1 or b.denominator!=1 or not 0<=a<10**8 or not 0<=b<10**8:
            continue
        x,y=int(a),int(b)
        mode=k
        if k==2 and y>=10:
            if x<10:
                x,y=y,x
            elif wide:
                mode="product"
            else:
                continue
        if k==3 and (division is None or not 1<=y<=(100 if wide else 99)):
            continue
        choices.setdefault(mode,[]).append((i,x,y))
    for mode,items in choices.items():
        for k in range(0,len(items),96):
            data=items[k:k+96]
            a=torch.tensor([digits(x,8) for _,x,y in data])
            if mode==3:
                b=torch.tensor([list(map(int,str(y).zfill(3))) for _,x,y in data])
                z,remain,ok=run_digits(division,neural,a.flip(-1),b)
                ok&=(remain==0).all(1)
            else:
                b=torch.tensor([digits(y,8) for _,x,y in data])
                if mode=="product":
                    z,ok=product(neural,a,b)
                else:
                    v,c,_=neural(a,b[:,None],text(NEURAL_OPERATION[mode]).expand(len(data),1,-1))
                    z=v[:,0].argmax(-1)
                    ok=c[:,0,-1].argmax(-1)==1
                z=z.flip(-1)
            for row,valid,(idx,_,_) in zip(z.tolist(),ok.tolist(),data,strict=True):
                if valid:
                    out[idx]=Q(int("".join(map(str,row))))
    return out


def replay_all(programs,evidence,constants,offset,core,division,cache=None):
    memory=[{**dict(enumerate(v)),**{offset-len(constants)+j:c for j,c in enumerate(constants)}} for v in evidence]
    from operator import add,sub,mul,truediv
    stopped={}
    newest={}
    for j,actions in enumerate(zip(*programs,strict=True)):
        ops=[]
        nodes=[]
        for i,(op,x,y) in enumerate(actions):
            if i in stopped:
                continue
            if op==4:
                stopped[i]=("finished",newest[i]) if i in newest else ("empty",None)
                continue
            a,b=memory[i].get(x),memory[i].get(y)
            if a is None or b is None:
                stopped[i]=("unknown_operands",None)
                continue
            ops.append((op,a,b))
            nodes.append(i)
        if not ops:
            break
        if core is None:
            values=[]
            for o,a,b in ops:
                try:
                    t=(add,sub,mul,truediv)[o](a,b)
                except ZeroDivisionError:
                    t=None
                values.append(t)
        elif cache is None:
            values=step_all(core,division,ops)
        else:
            missing=list(dict.fromkeys(k for k in ops if k not in cache))
            if missing:
                cache.update(zip(missing,step_all(core,division,missing),strict=True))
            values=[cache[k] for k in ops]
            if len(cache)>50000:
                cache.clear()
        for i,v in zip(nodes,values,strict=True):
            if v is None or max(v.numerator.bit_length(),v.denominator.bit_length())>128:
                stopped[i]=("invalid_or_unsupported",None)
            else:
                memory[i][offset+j]=v
                newest[i]=v
    return [stopped.get(i,("did_not_stop",None)) for i in range(len(programs))]
