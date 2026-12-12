"""Mixed-length multi-prompt inference, fixed single-layer bidirectional FP32 GRU.
Only the lexical atom selector is implemented. The two-action classifier is not
a correctness certificate. Rounding order differs from packed PyTorch GRUs.
"""
import torch
from torch.nn import functional as F
from d12a_fused_cpu import Fused
import d12a_broad_package as core
import d12a_projection_runtime as runtime

@torch.jit.script
def recurrence(base:torch.Tensor,hh:torch.Tensor,bias:torch.Tensor):
    # [time,2*models,batch,144], reverse input already uses per-row lengths.
    hidden=base.new_zeros((base.size(1),base.size(2),48))
    ys=base.new_empty((base.size(0),base.size(1),base.size(2),48))
    for t in range(base.size(0)):
        ir,iz,inn=base[t].chunk(3,-1)
        hr,hz,hn=torch.baddbmm(bias,hidden,hh).chunk(3,-1)
        r=torch.sigmoid(ir+hr);z=torch.sigmoid(iz+hz)
        n=torch.tanh(inn+r*hn)
        hidden=n+z*(hidden-n)
        ys[t]=hidden
    return ys

class Mixed(Fused):
    @torch.inference_mode()
    def __init__(self,models):
        super().__init__(models)
        self.part=self.w['part.weight'].transpose(0,1).flatten(1).contiguous()
    @torch.inference_mode()
    def scores(self,view):
        if not 1<=len(view)<=128:raise ValueError('expected batch size 1 to 128')
        for t,ns in view:
            if len(ns)==2:core.validate(t+('<n>',),ns+(1,))
            else:core.validate(t,ns)
        return self._batch(view)
    @torch.inference_mode()
    def _batch(self,rows):
        S=self.count;B=len(rows)
        x,c,q,p,m=core.tensorize([(t,None,ns,None,None)for t,ns in rows],self.v)
        ids=x.ne(0);L=x.shape[1];lens=ids.sum(1)
        parts=F.embedding_bag(c.reshape(-1,8),self.part,mode='mean',padding_idx=0).reshape(B,L,S,24).permute(2,0,1,3)
        u=torch.cat((self.w['word.weight'][:,x],parts,q.float()[None,:,:,None].expand(S,-1,-1,-1)),-1)
        # Reverse only the real prefix. Trailing padded recurrent outputs are
        # discarded, never included in document, goal or physical slot pools.
        rev=(lens[:,None]-1-torch.arange(L)[None,:]).clamp_min(0)
        rr=torch.arange(B)[:,None]
        merged=torch.cat((u,u[:,rr,rev,:]),0).reshape(2*S,B*L,73)
        base=torch.baddbmm(self.w['ihbias'],merged,self.w['ihweight'])
        y=recurrence(base.view(2*S,B,L,144).permute(2,0,1,3).contiguous(),
                     self.w['hhweight'],self.w['hhbias']).permute(1,2,0,3)
        z=torch.cat((y[:S],y[S:,rr,rev,:]),-1)
        z=z.masked_fill(~ids[None,:,:,None],0.)
        doc=z.sum(2)/lens[None,:,None]
        goal=(z*q[None,:,:,None]).sum(2)/q.sum(1).clamp_min(1)[None,:,None]
        ctx=z[:,rr,p,:]
        ctx[:,:,2]=torch.where((m.sum(1)==2)[None,:,None],doc+self.w['virtual'][:,None],ctx[:,:,2])
        slots=torch.cat((ctx,goal[:,:,None].expand(-1,-1,6,-1),doc[:,:,None].expand(-1,-1,6,-1)),-1).flatten(1,2)
        h=F.layer_norm(self._linear('slot.0',slots),(64,))
        h=F.gelu(h*self.w['slot.1.weight'][:,None]+self.w['slot.1.bias'][:,None])
        last=self._linear('end.2',F.gelu(self._linear('end.0',h))).reshape(S*B,36,9)
        H=h.reshape(S,B,6,64)
        a=H[:,:,:,None].expand(-1,-1,-1,6,-1)
        b=H[:,:,None].expand(-1,-1,6,-1,-1)
        pairs=torch.cat([a,b,a-b,a*b],-1).reshape(S,B*36,256)
        first=self._linear('pair.2',F.gelu(self._linear('pair.0',pairs))).reshape(S*B,144,9)
        links=torch.bmm(first[:,:,1:],last[:,:,1:].transpose(1,2))*(8**-.5)
        all_scores=(links+(first[:,:,0,None]+last[:,None,:,0])).reshape(S,B,144,36)
        result=[]
        for r,(t,ns) in enumerate(rows):
            hidden=core.lexical(t) if len(ns)==2 else None
            values=ns+(hidden,) if hidden else ns
            i,j=self.table[len(values)]
            result.append((hidden,values,all_scores[:,r,i,j].numpy()))
        return result
