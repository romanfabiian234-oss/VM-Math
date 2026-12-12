"""Opt-in single-prompt CPU fusion over the ensemble and GRU directions.

Same FP32 tensors; a different reduction order can round logits differently.
Only the CLI's fixed lexical atom selection is implemented. Arithmetic and
explicit assumptions use the unmodified d12a_projection_runtime decoder.
"""
from pathlib import Path
import argparse,json
import torch
from torch.nn import functional as F
import d12a_projection_runtime as runtime
import d12a_broad_package as core

@torch.jit.script
def _scan(x:torch.Tensor,hw:torch.Tensor,hb:torch.Tensor):
    # [2*S, T, 144]. All inputs in this call have one common length.
    hidden=x.new_zeros((x.size(0),1,48))
    output=x.new_empty((x.size(0),x.size(1),48))
    for t in range(x.size(1)):
        i=x[:,t:t+1,:]
        v=torch.baddbmm(hb,hidden,hw)
        ir,iz,inn=i.chunk(3,-1)
        hr,hz,hn=v.chunk(3,-1)
        r=torch.sigmoid(ir+hr)
        z=torch.sigmoid(iz+hz)
        nxt=torch.tanh(inn+r*hn)
        hidden=nxt+z*(hidden-nxt)
        output[:,t:t+1,:]=hidden
    return output

class Fused:
    """An inference-only snapshot of compatible mean-mode models, at batch size 1."""
    @torch.inference_mode()
    def __init__(self,models):
        if not models:raise ValueError('empty model collection')
        self.v=dict(models[0].v);self.count=len(models)
        if any(not isinstance(m,core.Virtual) or m.mode!='mean' or m.v!=self.v for m in models):
            raise ValueError('incompatible ensemble')
        states=[m.state_dict() for m in models]
        if any(w.dtype!=torch.float32 or w.device.type!='cpu' or not torch.isfinite(w).all() for d in states for w in d.values()):
            raise ValueError('expected finite CPU FP32')
        self.w={k:torch.stack([d[k] for d in states]) for k in states[0] if not k.startswith(('enc.','cue.'))}
        for part in ('ih','hh'):
            for role in ('weight','bias'):
                key='enc.'+role+'_'+part+'_l0'
                arr=torch.stack([d[key+suffix] for suffix in ('','_reverse') for d in states])
                self.w[part+role]=(arr.transpose(-2,-1).contiguous() if role=='weight' else arr[:,None,:])
        self.table={i:core.table(i).unbind(-1) for i in range(3,7)}

    def _linear(self,k,x):
        return torch.baddbmm(self.w[k+'.bias'][:,None,:],x,self.w[k+'.weight'].transpose(1,2))

    @torch.inference_mode()
    def logits(self,parsed):
        t,ns=parsed
        if len(ns)==2:core.validate(t+('<n>',),ns+(1,))
        else:core.validate(t,ns)
        x,c,q,p,m=core.tensorize([(t,None,ns,None,None)],self.v)
        wc=self.w['part.weight'][:,c[0],:]
        parts=(wc*c[0].ne(0)[None,:,:,None]).sum(2)/c[0].ne(0).sum(1).clamp_min(1)[None,:,None]
        u=torch.cat((self.w['word.weight'][:,x[0]],parts,q.float().unsqueeze(-1).expand(self.count,-1,-1)),2)
        combined=torch.cat((u,u.flip(1)),0)
        base=torch.baddbmm(self.w['ihbias'],combined,self.w['ihweight'])
        y=_scan(base,self.w['hhweight'],self.w['hhbias'])
        z=torch.cat((y[:self.count],y[self.count:].flip(1)),-1)
        doc=z.mean(1);goal=(z*q[...,None]).sum(1)/q.sum().clamp_min(1)
        ctx=z[:,p[0]]
        atom=core.lexical(t) if len(ns)==2 else None
        if atom is not None:ctx[:,2]=doc+self.w['virtual']
        values=ns+(atom,) if atom is not None else ns
        slots=torch.cat((ctx,goal[:,None].expand(-1,6,-1),doc[:,None].expand(-1,6,-1)),2)
        h=F.layer_norm(self._linear('slot.0',slots),(64,))
        h=F.gelu(h*self.w['slot.1.weight'][:,None]+self.w['slot.1.bias'][:,None])
        a=h[:,:,None,:].expand(-1,-1,6,-1);b=h[:,None,:,:].expand(-1,6,-1,-1)
        pairs=torch.cat([a,b,a-b,a*b],-1).reshape(self.count,36,256)
        first=self._linear('pair.2',F.gelu(self._linear('pair.0',pairs))).reshape(self.count,144,9)
        last=self._linear('end.2',F.gelu(self._linear('end.0',h))).reshape(self.count,36,9)
        i,j=self.table[len(values)]
        z=first[:,i,0]+last[:,j,0]
        link=torch.bmm(first[:,:,1:],last[:,:,1:].transpose(1,2))*(8**-.5)
        return atom,values,(z+link[:,i,j]).numpy()

    def predict(self,text,*,domain='integer',pooling='path'):
        runtime._policy(domain,pooling)
        try:parsed=core.parse_extended(text)
        except ValueError as e:return dict(status='abstain',reason=str(e))
        atom,values,z=self.logits(parsed)
        p,y=runtime.decode(values,z,domain,pooling)
        return dict(status='research_candidate',domain=domain,pooling=pooling,models=self.count,
                    implicit_atom=atom,slots=values,plan=p,checked_integer_answer=y)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'),required=True)
    p.add_argument('--domain',choices=runtime.DOMAINS,default='integer')
    p.add_argument('--pooling',choices=runtime.POOLING,default='path')
    p.add_argument('--prompt',required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    service=Fused([core.Virtual.from_archive(Path(f).read_bytes(),sig) for f,sig in a.model])
    print(json.dumps(service.predict(a.prompt,domain=a.domain,pooling=a.pooling),sort_keys=True))
