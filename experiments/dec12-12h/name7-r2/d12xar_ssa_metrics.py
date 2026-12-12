"""Name7 predeclared metrics on a frozen artifact; no model or threshold selection."""
import numpy as np
import d12xar_ssa_data as D
from statistics import median
PRIMARY=('joint3','joint4','deep6','deep10')
def primitive():
    return [(((3000003,c),(3000001,a),(3000002,b)),((3000004,o,(3000001,3000002,3000003)),))for a,b,c,o in D.anchors()]

def structural(weights,table,roles):
    a=weights['table']
    expected=np.array(table,dtype=int).reshape(9,49)
    decisive=lambda z: z.max(-1)>np.sort(z,axis=-1)[...,-2]
    cells=int(((a.argmax(-1)==expected)&decisive(a)).sum())
    if 'role'in weights:
        m=weights['role'];pairs=int(((m.argmax(-1)==np.array(roles))&decisive(m)).sum())
    else:pairs=int((weights['role_id']==np.array(roles)).sum())
    strength=float(weights['strength'])if 'strength'in weights else None
    bound=float(abs(weights['pos']).max())if 'pos'in weights else None
    # This is an equality certificate ONLY in arms that consume name equality.
    return dict(transitions=cells,pairs=pairs,marker_beats_position=(strength>bound if strength is not None else None))

def metrics(values,views,zero):
    report={}
    for k,items in views.items():
        y=np.array([x[1]for x in items])
        pred=values[k]if values[k].ndim==1 else values[k].argmax(1)
        hit=pred==y
        def hits(b):return [int(sum(hit&b)),int(sum(b))]
        fields=dict(correct=int(sum(hit)),n=len(hit),classes=[hits(y==i)for i in range(7)],nonzero=hits(y!=zero))
        if k in ('effect6','neutral6','rename6'):
            fields.update(pairs=len(y)//2,complete=int(sum(hit[::2]&hit[1::2])),changes=int(sum(pred[::2]!=pred[1::2])))
            fields['complete_by_opcode']=[int(sum(hit[i]and hit[i+1]for i in range(j*112,(j+1)*112,2)))for j in range(9)]
        report[k]=fields
    return dict(panels=report,rename_bytes_equal=values['rename6'].tobytes()==values['effect6'].tobytes())

def gate(out):
    data={a:p['panels']for a,p in out.items()};o=data['binding'];s=out['binding']['hard']
    margins={}
    for arm in ('absolute','cue','lookup','role','granted','induction'):
        for name,keys,stat,den in [('deep',PRIMARY[2:],'correct','n'),('effect',('effect6',),'complete','pairs')]:
            d=sum(o[k][stat]-data[arm][k][stat]for k in keys)
            total=sum(o[k][den]for k in keys)
            margins[arm+'_'+name]=[d,total]
    tests=dict(
        primitive=o['primitive']['correct']==3087 and s['transitions']==441,
        roles=s['pairs']==9,
        address=s['marker_beats_position'],
        overall=all(100*o[k]['correct']>=95*o[k]['n']for k in PRIMARY+('reuse8',)),
        by_class=all(10*h>=9*n>0 for k in PRIMARY for h,n in o[k]['classes']),
        effects=all(100*o[k]['complete']>=95*o[k]['pairs']for k in ('effect6','neutral6')),
        renamed=out['binding']['rename_bytes_equal'],
        controls=all(100*d>=(20 if k.startswith(('absolute','cue'))else -2)*n for k,(d,n)in margins.items()if not k.startswith('induction')))
    return dict(checks=tests,margins=margins,passed=all(tests.values()))
