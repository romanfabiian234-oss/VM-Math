"""Offline primitive supervision for the bounded hidden-rule grammar.

Only TRAIN demonstration *coordinates* select training rows. Their attached
outputs, source rule IDs, goals and query coordinates are not used. Supervision
covers guard and arm atoms on selected coordinates, not a held episode's
composed rule identity or its answer. No fixture is read.

The optional shell split is a distinct primitive-coordinate diagnostic:
training uses only coordinates of max(|x|) < 2 seen in TRAIN demos. It does
not replace or establish whole-rule orbit separation of induction episodes.
"""
from vm_hidden_rule_induction_data import training_rows
from vm_hidden_rule_program_data import GUARDS


def _point(x):
    try:
        x=tuple(x)
    except TypeError as exc:
        raise ValueError('expected a three-coordinate point') from exc
    if len(x)!=3 or any(type(v) is not int or not -2<=v<=2 for v in x):
        raise ValueError('expected three integers in [-2,2]')
    return x


def training_points(seed, exclude_shell=False):
    """Sorted unique TRAIN demonstration coordinates; optionally omit shell."""
    if type(seed) is not int or type(exclude_shell) is not bool:
        raise ValueError('expected integer seed and boolean shell control')
    points=set()
    for row in training_rows(seed):
        for x,_ in row['demos']:
            t=_point(x)
            if not exclude_shell or max(map(abs,t))<2:
                points.add(t)
    return tuple(sorted(points))


def labels(points):
    """Lists guard[N][54] (0 or 1) and values[N][54][8] (output + 7)."""
    guard=[]
    values=[]
    for raw in points:
        x=_point(raw)
        gr=[]
        vals=[]
        for i,j,k,minus,zero,rel in GUARDS:
            a,b,c=x[i],x[j],x[k]
            difference=(a-b if minus else a+b)-(0 if zero else c)
            gr.append(int(difference<0 if rel==0 else difference<=0 if rel==1 else difference==0))
            y=(a+c,a-c,b+c,b-c,b-a,c+1,1-c,a-1)
            vals.append([v+7 for v in y])
        guard.append(gr)
        values.append(vals)
    return guard,values
