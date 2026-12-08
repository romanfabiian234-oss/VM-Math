"""Neural pivot selection with a recurrent tied cell and a dense capacity control."""
from itertools import product

import numpy as np
import torch
from torch import nn

CAP=8


class PivotModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Both branches are always identical-size paired containers. Only
        # the selected head is used in fitting. Report active parameters too.
        self.recurrent=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,2))
        self.dense=nn.Sequential(nn.Linear(2*CAP,6),nn.Tanh(),nn.Linear(6,CAP+1))

    def encoded(self,flags,units,shape):
        return torch.cat((flags,units),-1).to(torch.float32).reshape(shape,-1)

    @torch.inference_mode()
    def selector(self,mode):
        if mode=="recurrent":
            # At inference at most sixteen feature combinations; compile
            # decisions from trained weights; all future runtime calls use them.
            z=torch.tensor(list(product((0,1),repeat=4)),dtype=torch.float32)
            t=self.recurrent(z).argmax(-1).numpy().reshape(2,2,2,2)
            return lambda e,u:cell_scan(e,u,t)
        if mode=="dense":
            @torch.inference_mode()
            def dense(e,u):
                e=np.asarray(e);u=np.asarray(u)
                check(e,u)
                x=np.zeros((1,CAP*2),dtype=np.float32);x[0,:len(e)]=e;x[0,CAP:CAP+len(u)]=u
                y=int(self.dense(torch.from_numpy(x)).argmax(-1))
                return -1 if y==CAP else y
            return dense
        raise ValueError("unknown model role")


def check(flags,units):
    if (flags.ndim!=1 or flags.shape!=units.shape or not 1<=len(flags)<=CAP or
            np.any((flags!=0)&(flags!=1)) or np.any((units!=0)&(units!=1)) or np.any(units>flags)):
        raise ValueError("bounded pivot flags contract")


def cell_scan(flags,units,cells):
    """Unroll the learned gate without resetting or guessing unresolved state."""
    a=np.asarray(flags);b=np.asarray(units);check(a,b)
    row=-1;unit=0
    for j,(e,u) in enumerate(zip(a,b)):
        if int(cells[int(row>=0),unit,int(e),int(u)])==1:row=j;unit=int(u)
    return row
