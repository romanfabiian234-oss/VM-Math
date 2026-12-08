"""Matched first vs nearest occurrence features for learned quantity pointer binding."""
import torch

from null_value_pointer import NullPointer


class AnchorPointer(NullPointer):
    def forward(self,z,mode="first"):
        valid=z.ne(0);T=z.shape[1]
        p=torch.arange(T,device=z.device)
        def rel(k):
            anchor=z.eq(k)
            if mode=="first":
                s=anchor.long().argmax(1)[:,None]
            elif mode=="nearest":
                past=torch.where(anchor,p[None],-T).cummax(1).values
                future=torch.where(anchor,p[None],2*T).flip((1,)).cummin(1).values.flip((1,))
                s=torch.where(p[None]-past<=future-p[None],past,future)
            else:raise ValueError("unknown anchor condition")
            return (32+p[None]-s).clamp(0,64)
        h=self.e(z)+self.p(rel(2))+.5*self.p(rel(3))
        h,_=self.seq(h)
        pooled=(h*valid[:,:,None]).sum(1)/valid.sum(1).clamp(min=1)[:,None]
        return self.role(h),self.valid(pooled),self.no_fact(pooled)
