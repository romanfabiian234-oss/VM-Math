"""Reproduce the authored TRAIN contrasts and nine representational collisions.
No private judgments, source data, model weights, or fitting are required.
Do not use these examples as held-out evaluation.
"""
import ast
import d12xa_minimal_stories as D
import d12xa_reference_probe as P
V=P.S.V;B=P.S.B;U=P.S.U
def decode(s):
    if type(s)is not str or not 0<len(s)<=70:raise ValueError('expression length')
    try:tree=ast.parse(s,mode='eval').body
    except SyntaxError:raise ValueError('syntax')
    if len(list(ast.walk(tree)))>24:raise ValueError('arity')
    ops={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}
    def node(t):
        if type(t)is ast.Name and t.id in ('x0','x1'):return t.id
        if type(t)is ast.Constant and type(t.value)is int and 1<=t.value<=60:return t.value
        if type(t)is not ast.BinOp or type(t.op)not in ops:raise ValueError('expression grammar')
        a,b=node(t.left),node(t.right);op=ops[type(t.op)]
        if type(a)is type(b)is int:
            if op!=0:raise ValueError('unsupported constant fold')
            return a+b
        return a,b,op
    def terminal(a):return type(a)in (int,str)
    t=node(tree)
    if terminal(t):raise ValueError('not two actions')
    mid,last,v=t
    if terminal(mid)and not terminal(last):
        mid,last=last,mid
        v={1:4,3:5}.get(v,v)
    if terminal(mid)or not terminal(last):raise ValueError('not two actions')
    i,j,u=mid
    args=(i,j,last)
    if not all(map(terminal,args))or 'x0'not in args or 'x1'not in args:raise ValueError('slots')
    consumed={};role=None;order=[]
    for x in args:
        if type(x)is int:
            if x not in V.FAMILIES[2:]:raise ValueError('hidden outside support')
            role=x;order.append(2)
        elif x in consumed:
            role=consumed[x];order.append(2)
        else:
            consumed[x]=int(x[1]);order.append(consumed[x])
    p=tuple(order)+(u,v)
    return role,p,V.key(role,p)
ANS=((42,30),(75,93),(69,55),(34,42),(129,115),(52,68),(68,92),(63,45),
     (144,48),(270,54),(216,54),(270,45),(44,22),(135,105),(60,36),(36,18),
     (68,60),(90,96),(24,28),(26,20),(31,26),(30,11),(17,41),(336,325),
     (42,33),(46,58),(36,45),(55,70),(31,44),(52,37),(132,264),(77,49),
     (31,11),(15,10),(24,18),(8,4),(364,624),(94,169),(43200,12),(1042,998),
     (62,20),(61,13),(157,13),(100,25),(34,51),(32,47),(18,9),(45,29))
def dataset():
    rs=[]
    for i,((family,pair),answers)in enumerate(zip(D.stories(),ANS,strict=True)):
        ls=[]
        for (expr,text),answer in zip(pair,answers,strict=True):
            _,(t,ns)=U.normalize(text)
            h,p,key=decode(expr)
            assert B.parse_extended(text)==(t,ns)
            assert V.evaluate(h,p,*ns)==answer,(i,expr,ns)
            rs.append((t,[p],ns,answer,h));ls.append(key)
        assert ls[0]!=ls[1]and rs[-1][2]==rs[-2][2]and rs[-1][0]!=rs[-2][0]
    assert len(set(r[0]for r in rs))==len(rs)
    return rs

def replay():
    data=dataset();hits=[];new=0
    for i,(_,pair)in enumerate(D.stories()):
        a,b=pair[0][1],pair[1][1]
        x,y=data[2*i:2*i+2]
        result=P.compare(a,b)
        assert result['same_numbers'] and x[3]!=y[3]
        old_a,new_a=P.features(a);old_b,new_b=P.features(b)
        assert (old_a==old_b)==result['legacy_equal']
        assert (new_a==new_b)==result['aligned_equal']
        new+=result['aligned_equal']
        if not result['legacy_equal']:continue
        first,second=[(r[4],r[1][0])for r in (x,y)]
        witness=P.witness(a,b,first,second)
        assert witness is not None and abs(witness[2])>1e-12
        hits.append(dict(pair_0_based=i,old_tensor_sha256=old_a,combined_hashes=(new_a,new_b),
               values=x[2],answers=(x[3],y[3]),classes=(V.key(*first),V.key(*second)),witness=witness))
    assert len(hits)==9 and new==0
    return dict(n_pairs=len(data)//2,old=len(hits),new=new,collisions=hits)
if __name__=='__main__':
    import json
    print(json.dumps(replay(),indent=2))
