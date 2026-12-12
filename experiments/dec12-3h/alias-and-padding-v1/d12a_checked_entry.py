"""Guarded, opt-in entry for V708-compatible bidirectional GRUs.

CPU, one-layer bidirectional GRU, batch-first. Inputs are nonempty post-padded
int64 token ids (zero reserved) and four floating cues of the model dtype.
No corpus, model weights, decoding labels or runner dependencies. Invalid
inputs raise ValueError; this is a shape/mask guard and not task validation.
"""
import torch

def check(net,x,z):
    if not isinstance(x,torch.Tensor) or not isinstance(z,torch.Tensor):
        raise ValueError('tensors required')
    if x.ndim!=2 or x.numel()==0 or z.shape!=(*x.shape,4):
        raise ValueError('non-empty (B,T) and (B,T,4) expected')
    if (x.layout!=torch.strided or z.layout!=torch.strided or x.dtype!=torch.long
        or z.dtype!=net.aux.weight.dtype or x.device.type!='cpu' or x.device!=z.device
        or x.device!=net.emb.weight.device or x.device!=net.aux.weight.device):
        raise ValueError('incompatible layout, dtype or device')
    active=x.ne(0)
    if not active[:,0].all() or (active[:,1:] & ~active[:,:-1]).any():
        raise ValueError('non-empty right-padded rows required')
    if int(x.min())<0 or int(x.max())>=net.emb.num_embeddings:
        raise ValueError('token outside the vocabulary')
    if not (torch.isfinite(z).all(-1) | ~active).all():
        raise ValueError('nonfinite active cue')
    return active.sum(1)

@torch.inference_mode()
def predict(net,x,z):
    lengths=check(net,x,z)
    end=int(lengths.max())
    x,z=x[:,:end],z[:,:end]
    if int(lengths.min())==end:
        _,h=net.rnn(net.emb(x)+net.aux(z))
        return net.out(torch.cat([h[0],h[1]],-1))
    return net(x,z)
