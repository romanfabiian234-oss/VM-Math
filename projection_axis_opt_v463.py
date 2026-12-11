"""Choose the shorter finite axis and independently transport verified witnesses."""
from fractions import Fraction as F
from bounded_projection_receipt_v462 import certify,verify

def oriented(box,facts,goal,axis):
    if type(axis) is not int or axis not in (0,1):raise ValueError('invalid axis')
    if axis==0:return box,facts,goal
    return tuple(reversed(box)),[(b,a,sign,c) for a,b,sign,c in facts],(goal[1],goal[0],goal[2])

def make_receipt(box,facts,goal):
    axis=int(box[1][1]-box[1][0]<box[0][1]-box[0][0])
    b,e,o=oriented(box,facts,goal,axis)
    return dict(axis=axis,rows=certify(b,e))
def check_receipt(box,facts,goal,receipt):
    axis=receipt.get('axis')
    if type(axis) is not int or axis not in (0,1) or not isinstance(receipt.get('rows'),list):return None
    b,e,o=oriented(box,facts,goal,axis)
    result=verify(b,e,o,receipt['rows'])
    if result is None:return None
    if axis:
        result['witnesses']=tuple(tuple(reversed(x)) if x is not None else None for x in result['witnesses'])
    return result
