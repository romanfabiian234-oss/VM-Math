"""Naturally released same-body single-operation goal discriminations, SVAMP diagnostic only."""
import argparse, ast, collections, hashlib, itertools, json, re
from fractions import Fraction
from pathlib import Path
from research_gsm_role_margin_v416 import atomic_json,calc,CALC,SHA,TOKEN,OPS
from research_gsm_operator_retrieval_v423 import preds

DIG=re.compile(r'(?<![\w.])\d+(?:\.\d+)?(?![\w.])')
num=lambda text:[Fraction(m[0]) for m in DIG.finditer(text)]
normalize=lambda text:' '.join(TOKEN.findall(text.lower()))
def mask(text):
    return tuple('<n>' if t.isascii() and t.isdigit() else t for t in TOKEN.findall(text.lower().replace('’',"'")))

def train_set(path):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=SHA['train']:raise ValueError('unexpected GSM train')
    seen=set();train=[];dev=[]
    for ln in b.splitlines():
        r=json.loads(ln); q=r['question'];answer=r['answer']
        a=re.findall(r'<<(.*?)>>',answer)
        exact=re.search(r'####\s*(\d+)\s*$',answer)
        if len(a)!=1 or not exact or not (m:=CALC.fullmatch(a[0])):continue
        x,o,y,z=m.groups();x,y,z=map(int,(x,y,z));op=OPS.index(o)
        if x==y or calc(x,op,y)!=z or z!=int(exact[1]):continue
        if any(num(q).count(n)!=1 for n in (x,y)):continue
        s=mask(q)
        if s in seen:continue
        seen.add(s);pool=dev if int(hashlib.sha256(' '.join(s).encode()).hexdigest(),16)%5==0 else train
        pool.append((s,(0,1,0,op,op)))
    return train,dev,seen

def select(path,seen):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!='5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e':raise ValueError('unexpected source')
    groups=collections.defaultdict(dict); reasons=collections.Counter()
    for r in json.loads(b):
        ast_ops={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}
        try: node=ast.parse(r['Equation'].strip(),mode='eval').body
        except SyntaxError: reasons['syntax']+=1;continue
        if not isinstance(node,ast.BinOp) or type(node.op) not in ast_ops or any(
            not isinstance(x,ast.Constant) or type(x.value) not in (int,float) for x in (node.left,node.right)):
            reasons['not_direct_single_operator']+=1;continue
        x,y=(Fraction(str(s.value)) for s in (node.left,node.right)); op=ast_ops[type(node.op)]
        if op==3 and not y:
            reasons['zero_divisor']+=1;continue
        z=(x+y if op==0 else x-y if op==1 else x*y if op==2 else x/y)
        if z!=Fraction(str(r['Answer'])):
            reasons['different_author_answer']+=1;continue
        body=r['Body']; q=r['Question']; text=body+' '+q
        if x==y or any(num(body).count(k)!=1 for k in (x,y)):
            reasons['operands_not_unique_in_fixed_facts']+=1;continue
        key=mask(text)
        if key in seen:
            reasons['masked_train_overlap']+=1;continue
        groups[normalize(body)].setdefault(normalize(q),(key,(0,1,0,op,op),z))
    picked=[]
    for body,cases in sorted(groups.items()):
        opts=sorted(cases.items())
        for (_,a),(_,b) in itertools.combinations(opts,2):
            if a[1][-1]!=b[1][-1] and a[2]!=b[2]:
                picked.append((a,b));break
    return picked,{**reasons,'eligible_bodies':len(groups),'admitted_pairs':len(picked)}

def eval_group(ws,expected):
    return dict(items=len(expected),individual=sum(l==r for l,r in zip(ws,expected)),
      complete_pairs=sum(ws[i:i+2]==expected[i:i+2] for i in range(0,len(ws),2)),
      predicted_operation_change_pairs=sum(ws[i]!=ws[i+1] for i in range(0,len(ws),2)))
def main():
    p=argparse.ArgumentParser()
    for k in ('svamp','train','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    T,D,seen=train_set(a.train); groups,ret=select(a.svamp,seen)
    if len(groups)<8 or len(T)<80:
        atomic_json(a.out,dict(route='insufficient_same_body_pairs',fit=len(T),development=len(D),screen=ret));return
    H=[(x,y) for g in groups for x,y,_ in g]
    truth=[r[1][-1] for r in H]
    major=collections.Counter(r[1][-1] for r in T).most_common(1)[0][0]
    out=dict(majority=eval_group([major]*len(H),truth))
    for mode in ('full','goal'):
        val=preds(T,D,mode); gold=[y[-1] for _,y in D]
        k=max([1,3,5,9,15,25],key=lambda i:(sum(p[0]==g for p,g in zip(val(i),gold)),-i))
        q=preds(T,H,mode)(k)
        out[mode]=dict(k=k,**eval_group([p[0] for p in q],truth))
    atomic_json(a.out,dict(route='fixed_fact_operator_diagnostic',fit=len(T),development=len(D),screen=ret,metrics=out))
if __name__=='__main__':main()
