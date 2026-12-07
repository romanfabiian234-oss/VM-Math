"""Experiment with bounded dyadic stack blocks, with exact spill and restoration."""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import random
import resource
import sys
import time

from typed_stack import explicit,scalar

BLOCK=26


class Stack:
    def __init__(self):
        self.h=0.
        self.depth=0
        self.old=array("d")

    def push(self,val):
        if type(val) is not int or not 1<=val<=3:
            raise ValueError("symbol outside alphabet")
        if self.depth==BLOCK:
            self.old.append(self.h)
            self.h=0.
            self.depth=0
        self.h=(self.h+val)*.25
        self.depth+=1

    def pop(self):
        if self.depth==0:
            if not self.old:
                raise IndexError("empty")
            self.h=self.old.pop()
            self.depth=BLOCK
        q=4.*self.h
        val=int(q)
        if not 1<=val<=3:
            raise RuntimeError("precision invariant failed")
        self.h=q-val
        self.depth-=1
        return val

    def empty(self):
        return self.depth==0 and not self.old


def chunked(seq):
    s=Stack()
    for t in seq:
        if t>0:
            s.push(t)
        elif s.empty() or s.pop()!=-t:
            return False
    return s.empty()


def bytes_stack(seq):
    s=bytearray()
    for t in seq:
        if t>0:
            s.append(t)
        elif not s or s.pop()!=-t:
            return False
    return not s


def row(r,pairs,forced):
    stack=[]
    seq=[]
    for i in range(forced):
        t=r.randint(1,3)
        stack.append(t)
        seq.append(t)
    opens=forced
    while stack or opens<pairs:
        if opens<pairs and (not stack or r.random()<.48):
            t=r.randint(1,3)
            stack.append(t)
            seq.append(t)
            opens+=1
        else:
            seq.append(-stack.pop())
    return seq


def panels(seed,n,pairs,forced):
    r=random.Random(seed)
    for _ in range(n):
        a=row(r,pairs,forced)
        yield a,True
        j=r.choice([i for i,t in enumerate(a) if t<0])
        b=a.copy()
        b[j]=-(1+(-b[j])%3)
        yield b,False


def storage(depth):
    s=Stack()
    py=[]
    by=bytearray()
    for i in range(depth):
        v=1+i%3
        s.push(v)
        py.append(v)
        by.append(v)
    # State data only (list elements are shared small ints); not whole-process RSS.
    return {"list_slots":sys.getsizeof(py),"bytearray":sys.getsizeof(by),
            "float_blocks_array":sys.getsizeof(s.old)+sys.getsizeof(s.h)+sys.getsizeof(s.depth)}


def run():
    start=time.process_time()
    report={}
    for limit,n in ((24,100),(60,180),(150,550),(700,1200)):
        widths=list(panels(147211+limit,96,n,limit))
        out={}
        for name,fn in (("list",explicit),("float_no_spill",scalar),("bytes",bytes_stack),("float_spill",chunked)):
            t=time.perf_counter()
            c=Counter(total=len(widths))
            for seq,g in widths:
                y=fn(seq)
                c["right"]+=int(y==g)
                c["valid_rejected"]+=int(g and not y)
                c["invalid_accepted"]+=int(y and not g)
            out[name]={"counts":c,"wall_s":time.perf_counter()-t}
        report[limit]=out
    return {"panels":report,"state_bytes":{n:storage(n) for n in (26,256,4096)},
            "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),sort_keys=True,indent=2)+"\n")
