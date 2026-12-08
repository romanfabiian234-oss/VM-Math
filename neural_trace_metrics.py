"""Check plan shape against reference operators, without feeding it to the model."""
from collections import Counter


def compare_shape(program,reference):
    if reference is None:
        return {}
    target=tuple(reference)
    predicted=[]
    for action,_,_ in program:
        if action==4:
            actual=tuple(predicted)
            return dict(rows=1,has_stop=1,equal_number_steps=int(len(actual)==len(target)),
                        equal_operator_order=int(actual==target),
                        equal_operator_multiset=int(Counter(actual)==Counter(target)))
        predicted.append(action)
    return dict(rows=1,has_stop=0,equal_number_steps=0,
                equal_operator_order=0,equal_operator_multiset=0)
