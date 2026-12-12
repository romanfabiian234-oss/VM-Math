"""Proof-backed repeated-quantity catalog for exactly two visible inputs.
Virtualslot2 is an alias of physicalslot family0or1. Classkeys compare bound
partial integer maps, not lifted three-independent-slot maps or source-family
recognition. Strict-family metric can compare (family,key(family,plan)) instead.
No constants, source text, input values or arbitrary programs are supported.
"""
from itertools import permutations
PERMS={p:i for i,p in enumerate(permutations(range(3)))}
TABLE=(0, 1, 2, 3, 4, 5, 6, 4, 7, 8, 1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 15, 19, 20, 0, 6, 21, 22, 23, 24, 1, 4, 25, 26, 1, 27, 28, 29, 12, 30, 31, 32, 33, 34, 13, 15, 35, 13, 0, 1, 2, 3, 4, 5, 1, 23, 36, 37, 6, 38, 10, 11, 12, 13, 14, 15, 39, 40, 41, 32, 42, 43, 0, 1, 2, 3, 4, 5, 1, 23, 36, 37, 6, 38, 10, 11, 12, 13, 14, 15, 39, 40, 41, 32, 42, 43, 0, 6, 21, 22, 23, 24, 1, 4, 25, 26, 1, 27, 28, 29, 12, 30, 31, 32, 33, 34, 13, 15, 35, 13, 0, 1, 2, 3, 4, 5, 6, 4, 7, 8, 1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 15, 19, 20, 44, 45, 46, 47, 48, 49, 45, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 44, 45, 46, 47, 48, 49, 45, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 44, 45, 46, 47, 48, 49, 53, 48, 67, 68, 45, 69, 55, 56, 57, 58, 59, 60, 70, 71, 72, 60, 73, 74, 44, 53, 21, 75, 50, 76, 45, 48, 25, 77, 45, 27, 78, 79, 57, 80, 81, 64, 82, 83, 58, 60, 84, 58, 44, 45, 46, 47, 48, 49, 53, 48, 67, 68, 45, 69, 55, 56, 57, 58, 59, 60, 70, 71, 72, 60, 73, 74, 44, 53, 21, 75, 50, 76, 45, 48, 25, 77, 45, 27, 78, 79, 57, 80, 81, 64, 82, 83, 58, 60, 84, 58)
SIGNED_COMPLETE=True
UNSIGNED_SEPARATORS_COMPLETE=True
def key(family,plan):
 if type(family)is not int or family not in(0,1):raise ValueError('family0or1required')
 if not isinstance(plan,(tuple,list))or len(plan)!=5 or any(type(x)is not int for x in plan):raise ValueError('typedprogramrequired')
 i,j,k,u,v=plan
 if {i,j,k}!={0,1,2}or not 0<=u<4 or not 0<=v<6:raise ValueError('three distinct formal positions0,1,2 required')
 return TABLE[family*144+(PERMS[i,j,k]*4+u)*6+v]
