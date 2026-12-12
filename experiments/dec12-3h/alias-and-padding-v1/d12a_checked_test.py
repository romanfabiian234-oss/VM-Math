"""Portable regression exercising the public adapter without private weights."""
import argparse,itertools,json
from pathlib import Path
import torch
from torch import nn
from d12a_checked_entry import predict

class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(37,40,padding_idx=0)
        self.aux=nn.Linear(4,40,bias=False)
        self.rnn=nn.GRU(40,24,bidirectional=True,batch_first=True)
        self.out=nn.Linear(48,5)
    def forward(self,x,z):
        packed=nn.utils.rnn.pack_padded_sequence(self.emb(x)+self.aux(z),(x>0).sum(1).cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.rnn(packed)
        return self.out(torch.cat([h[0],h[1]],dim=-1))

@torch.inference_mode()
def run():
    torch.manual_seed(19283)
    net=Fixture().eval()
    # Ambiguous batch; effective lengths are 2,3. The actual rightmost token
    # of the first row is not visible to the count-based legacy encoder.
    x=torch.tensor([[1,0,2],[3,4,5]])
    z=torch.randn(2,3,4)
    alt=x.clone();alt[0,2]=17
    assert torch.equal(net(x,z),net(alt,z))
    invalid=[(x,z),(alt,z),(x.int(),z),(x,z[:,:,:3]),(None,z),(x,None),(x[:0],z[:0]),(x[:,:0],z[:,:0])]
    for row in ([0,0,0],[0,1,2],[-1,2,3],[1,2,37]):
        wrong=x.clone();wrong[0]=torch.tensor(row);invalid.append((wrong,z))
    good=torch.ones((2,3),dtype=torch.long)
    for f in (float('nan'),float('inf'),-float('inf')):
        wrong=z.clone();wrong[0,0,0]=f;invalid.append((good,wrong))
    invalid.extend([(good.float(),z),(good,z.double()),(good,z.transpose(0,1)),(good[:,None],z)])
    for pair in invalid:
        try:predict(net,*pair)
        except ValueError:continue
        raise AssertionError('bad input accepted')
    # Exhaustively exercise small row masks against the prefix property. Every
    # malformed position, including the final mixed batch element, is rejected.
    legal=reject=flips=0;largest=0.
    for length in range(1,9):
        fixed=torch.ones((3,length),dtype=torch.long)
        z=torch.randn(3,length,4)
        for mask in itertools.product((0,1),repeat=length):
            offset=(sum(mask)+length)%3
            x=fixed.clone();x[offset]=torch.tensor(mask)
            ok=mask[0] and all(x>=y for x,y in zip(mask,mask[1:]))
            try:actual=predict(net,x,z)
            except ValueError:
                assert not ok
                reject+=1
            else:
                assert ok
                torch.testing.assert_close(actual,net(x,z),atol=1e-5,rtol=1e-5)
                legal+=1
    n=0
    for batch in (1,2,7,17,32,63):
        for width in (1,4,19,46):
            lens=torch.randint(1,width+1,(batch,))
            raw=torch.randint(1,37,(batch,2*width))[:,::2]
            cues=torch.randn(batch,2*width,4)[:,::2]
            raw[torch.arange(width)[None,:]>=lens[:,None]]=0
            cues[raw==0]=float('nan')
            ref=torch.cat([net(raw[i:i+1,:l],cues[i:i+1,:l]) for i,l in enumerate(lens)])
            for extra in (0,13):
                r=torch.nn.functional.pad(raw,(0,extra)) if extra else raw
                c=torch.nn.functional.pad(cues,(0,0,0,extra),value=float('inf')) if extra else cues
                logits=predict(net,r,c)
                torch.testing.assert_close(logits,ref,atol=1e-5,rtol=1e-5)
                largest=max(largest,float((logits-ref).abs().max()))
                flips+=int((logits.argmax(-1)!=ref.argmax(-1)).sum())
                n+=batch
    assert not flips and legal==36 and reject==474
    return dict(route='portable_checked_mixed_regression',legacy_silent_drop=True,malformed_groups=len(invalid),legal_masks=legal,
                rejected_masks=reject,valid_views=n,max_abs=largest,flips=flips,torch=str(torch.__version__),private_data=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();torch.set_num_threads(a.threads);r=run()
    if a.out:a.out.write_text(json.dumps(r,indent=2)+'\n')
    else:print(json.dumps(r,indent=2))
