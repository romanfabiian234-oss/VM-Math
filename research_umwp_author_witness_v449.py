"""Cross-reference humans' UMWP bound edits with original verified arithmetic equations."""
import argparse,ast,collections,hashlib,json,operator,re
from fractions import Fraction as F
from pathlib import Path
from research_umwp_answerability_v446 import SHA,words
from experiment_queue import atomic

AUTHORS={'SVAMP':'5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e',
         'MultiArith':'a1fdbc08df5afe418ab0d72b530114712f20e73ed5a8ac9c4f5c3147e3272a25'}
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
DIGIT=re.compile(r"\d+(?:\.\d+)?\Z")
def normal(text):
    return tuple(str(F(t)) if DIGIT.fullmatch(t) else t for t in words(text) if t not in {",",".","?","!"})
def data(path,pin,line=False):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=pin:raise ValueError("unexpected bytes")
    return list(map(json.loads,b.splitlines())) if line else json.loads(b)

def make_expr(source):
    parts=source.strip().split('=')
    if len(parts)==1:s=parts[0]
    elif len(parts)==2 and parts[0].strip().lower()=='x':s=parts[1]
    else:raise ValueError('unsupported equation form')
    s=s.strip()
    if not re.fullmatch(r'[0-9.+*/()\- ]{1,128}',s):raise ValueError('unsupported equation segment')
    root=ast.parse(s,mode='eval').body
    nums=[]
    def parse(r,level=0):
        if level>9:raise ValueError('too deep')
        if isinstance(r,ast.Constant) and type(r.value) in (float,int):
            literal=ast.get_source_segment(s,r)
            if not DIGIT.fullmatch(literal):raise ValueError('unexpected numeric value')
            n=F(literal);nums.append(n);return n
        if isinstance(r,ast.BinOp) and type(r.op) in OPS:
            return (type(r.op),parse(r.left,level+1),parse(r.right,level+1))
        raise ValueError('unsupported arithmetic expression')
    return parse(root),nums

def evaluate(tree,old,new):
    if isinstance(tree,F):return new if tree==old else tree
    o,a,b=tree
    return OPS[o](evaluate(a,old,new),evaluate(b,old,new))

def compare(b,old):
    if b=='strict_lower':return range(old+1,old+501)
    if b=='incl_lower' or b=='inclusive_lower':return range(old,old+501)
    if b=='strict_upper':return range(max(1,old-500),old)
    if b=='inclusive_upper':return range(max(1,old-500),old+1)
    raise ValueError('unknown bound')

def main():
    p=argparse.ArgumentParser()
    for k in ('source','admit','svamp','arith','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    um={r['id']:r for r in data(a.source,SHA,True)}
    admission=json.loads(Path(a.admit).read_text());assert admission['dataset_sha256']==SHA
    idx=collections.defaultdict(list)
    for r in data(a.svamp,AUTHORS['SVAMP']):
        idx[('SVAMP',normal(r['Body']+' '+r['Question']))].append((r['Equation'],r['Answer']))
    for r in data(a.arith,AUTHORS['MultiArith']):
        if len(r['lEquations'])==len(r['lSolutions'])==1:
            idx[('MultiArith',normal(r['sQuestion']))].append((r['lEquations'][0],r['lSolutions'][0]))
    C=collections.Counter(); records=[]
    for q in admission['pairs']:
        src=q['source']
        if src=='GSM8K':continue
        p=um[q['parent_id']]; choices=idx[(src,normal(p['question']))]
        if len(choices)!=1:C[(src,'missing_or_duplicate_author_root')]+=1;continue
        expression,x=choices[0];k=q['number_token_index']
        tokens=words(p['question']);old=F(q['digit'])
        if F(tokens[k])!=old or sum(F(t)==old for t in tokens if DIGIT.fullmatch(t))!=1:
            C[(src,'ambiguous_bound_operand')]+=1;continue
        try:expr,literals=make_expr(expression)
        except (SyntaxError,ValueError):C[(src,'equation_not_supported')]+=1;continue
        number_counts=collections.Counter(F(t) for t in tokens if DIGIT.fullmatch(t))
        if literals.count(old)!=1 or any(number_counts[t]!=1 for t in literals) or len(set(literals))!=len(literals):
            C[(src,'nongrounded_or_repeated_equation_operands')]+=1;continue
        truth=evaluate(expr,old,old)
        if len(p['answer'])!=1 or truth!=F(str(p['answer'][0])) or truth!=F(str(x)):
            C[(src,'independent_label_disagreement')]+=1;continue
        w=[]
        for z in compare(q['direction'],int(old)):
            try:y=evaluate(expr,old,F(z))
            except ZeroDivisionError:continue
            if y<0 or (truth.denominator==1 and y.denominator!=1) or (w and y==F(w[0][1])):continue
            w.append((z,str(y)))
            if len(w)==2:break
        if len(w)!=2:C[(src,'fewer_than_two_legal_witnesses')]+=1;continue
        C[(src,'arithmetically_corroborated')]+=1
        records.append(dict(source=src,id=q['id'],parent=q['parent_id'],direction=q['direction'],
                            witnesses=w,verified_answer=str(truth)))
    by=collections.defaultdict(dict)
    for (src,k),n in sorted(C.items()):by[src][k]=n
    assert sum(C.values())==40
    atomic(Path(a.out),dict(route='author_equation_punctuation_normalized_witness_gate',counts=dict(by),total=len(records),
        records=records,limitation='Original-source equation, both answer keys and exact arithmetic only. Human review must check all remaining premises and pragmatics. Dataset raw text not exported.'))
if __name__=='__main__':main()
