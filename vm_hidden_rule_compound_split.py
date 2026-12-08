"""Predeclared primitive-composition holdout (loss masks only).

Guard descriptors are (subtract, rhs_third, relation); relation IDs 0,1,2
mean <, <=, ==. All grammar-allowed physical role permutations of the three
frozen descriptors are excluded. Literal arm layouts 5,6,7 are excluded as
layouts; the numerical inputs +1/-1 remain in plain-coordinate TRAIN.
This module does not filter semantic episode sources or inference candidates.
"""
from collections import Counter
from itertools import combinations, permutations

from vm_hidden_rule_program_data import GUARDS


HELD_GUARD_DESCRIPTORS = frozenset((
    (True,True,2),
    (False,False,1),
    (True,False,0),
))
ARM_HELD = (5,6,7)


def _descriptor(row):
    _,_,_,subtract,use_zero,relation=row
    return subtract,not use_zero,relation


GUARD_HELD=tuple(g for g,row in enumerate(GUARDS)
                 if _descriptor(row) in HELD_GUARD_DESCRIPTORS)
GUARD_SEEN=tuple(g for g in range(len(GUARDS)) if g not in GUARD_HELD)
ARM_SEEN=tuple(a for a in range(8) if a not in ARM_HELD)


def held_guard(g):
    if type(g) is not int or not 0<=g<len(GUARDS):
        raise ValueError('guard ID outside frozen grammar')
    return g in GUARD_HELD


def held_arm(a):
    if type(a) is not int or not 0<=a<8:
        raise ValueError('arm ID outside frozen grammar')
    return a in ARM_HELD


def coverage():
    """Exact allowed-factor/interaction coverage, including absent cells."""
    labels=('subtract','rhs_third','relation')
    before=[_descriptor(z) for z in GUARDS]
    seen=[before[g] for g in GUARD_SEEN]
    proof={}
    for desc in sorted(HELD_GUARD_DESCRIPTORS):
        roles={r[:3] for r in GUARDS if _descriptor(r)==desc}
        expected={p for p in permutations(range(3)) if desc[0] or p[0]<p[1]}
        detached={GUARDS[g][:3] for g in GUARD_HELD if before[g]==desc}
        assert roles==expected==detached
        assert all(before[g]!=desc for g in GUARD_SEEN)
        proof[str(desc)]={'allowed_roles':sorted(expected),'held_roles':sorted(detached)}
    factor={}
    for n in (1,2):
        for axes in combinations(range(3),n):
            project=lambda data:set(tuple(d[j] for j in axes) for d in data)
            universe=project(before)
            remains=project(seen)
            factor[' × '.join(labels[j] for j in axes)]=dict(
                grammar=len(universe),seen=len(remains),missing=sorted(universe-remains))
    def role_pair(data,j):
        return {(r[:3],_descriptor(r)[j]) for r in data}
    also={}
    for t,n in enumerate(labels):
        possible=role_pair(GUARDS,t)
        existing=role_pair((GUARDS[g] for g in GUARD_SEEN),t)
        also['physical_roles × '+n]=dict(grammar=len(possible),seen=len(existing),
                                        missing=sorted(possible-existing))
    return dict(guards_seen=len(GUARD_SEEN),guards_held=len(GUARD_HELD),
                arms_seen=len(ARM_SEEN),arms_held=len(ARM_HELD),
                seen_descriptor_combinations=len(set(seen)),full_descriptor_combinations=len(set(before)),
                held_by_descriptor=dict(Counter(str(before[g]) for g in GUARD_HELD)),
                complete_role_exclusion=proof,broad_factor_coverage=factor,role_factor_coverage=also)


def coordinate_coverage(seeds=(37,83)):
    """Verify ordinary TRAIN covers literal operand magnitudes, not layouts."""
    from vm_hidden_rule_atoms_data import training_points
    info={}
    for seed in seeds:
        pts=training_points(seed)
        by_point={v:sum(v in p for p in pts) for v in (-1,0,1)}
        by_slot={v:[sum(p[i]==v for p in pts) for i in range(3)] for v in (-1,0,1)}
        assert all(n>0 for line in by_slot.values() for n in line)
        info[seed]=dict(points=len(pts),vectors_containing_literal=by_point,
                        literal_frequency_by_coordinate=by_slot)
    return info
