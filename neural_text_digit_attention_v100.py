"""V100: matched numeral-conditioned versus pooled-question eligibility attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from neural_text_digit_selection_v99 import Model as Base, WIDTH, MAX_DIGIT_WIDTH, INTENTS, collate, number_strings


class Model(Base):
    def __init__(self, arm="active"):
        if arm not in ("active", "control"):
            raise ValueError("arm must be active or control")
        super().__init__()
        self.arm = arm
        self.attn_query = nn.Linear(2 * WIDTH, 8, bias=False)
        self.attn_key = nn.Linear(2 * WIDTH, 8, bias=False)
        self.attn_value = nn.Linear(2 * WIDTH, 8, bias=False)
        self.attn_out = nn.Linear(8, 1, bias=False)
        self.attn_gain = nn.Parameter(torch.zeros(()))

    def attend(self, z, n, q, q_mask, num_mask):
        source = n if self.arm == "active" else q[:, None, :].expand_as(n)
        scores = self.attn_query(source) @ self.attn_key(z).transpose(-2, -1) / math.sqrt(8)
        allowed = num_mask[..., None] & q_mask[:, None, :]
        weights = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
        weights = weights.masked_fill(~allowed, 0.)
        raw = self.attn_out(weights @ self.attn_value(z)).squeeze(-1)
        active = num_mask & q_mask.any(-1, keepdim=True)
        return weights, (self.attn_gain * raw).masked_fill(~active, 0.)

    def forward(self,words,parts,mask,question,num_pos,num_mask,number_digits,number_digit_mask,number_magnitude):
        if (number_digits.ndim!=3 or number_digits.shape!=number_digit_mask.shape
            or number_digits.shape[:2]!=num_mask.shape or number_digit_mask.dtype!=torch.bool
            or number_digits.dtype!=torch.long or not 1<=number_digits.shape[-1]<=MAX_DIGIT_WIDTH
            or number_magnitude.shape!=num_mask.shape or not torch.equal(number_digit_mask.any(-1),num_mask)
            or not ((number_digits>=0)&(number_digits<=9)).all() or not torch.isfinite(number_magnitude[num_mask]).all()):
            raise ValueError('bad physical digit descriptors')
        b,w,k=parts.shape
        chars=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,mode='mean',padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+chars
        coords=torch.arange(w,device=words.device);physical=((num_pos[...,None]==coords)&num_mask[...,None]).any(1)
        e=self.numeric_digit(number_digits);m=number_digit_mask.to(e.dtype)
        length=m.sum(-1,keepdim=True);denom=length.clamp_min(1)
        mean=(e*m[...,None]).sum(-2)/denom
        order=(e*(m.cumsum(-1)/denom*m)[...,None]).sum(-2)/denom
        desc=torch.cat((mean,order,length/MAX_DIGIT_WIDTH,number_magnitude.to(e.dtype).masked_fill(~num_mask,0.)[...,None]),-1)
        num=self.numeric_features(desc).tanh()*num_mask[...,None]
        vals=emb.new_zeros(emb.shape).scatter_add(1,num_pos[...,None].expand_as(num),num)
        emb=torch.where(physical[...,None],self.number+vals,emb)
        z=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        z=nn.utils.rnn.pack_padded_sequence(z,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        z,_=self.encoder(z)
        z,_=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=w)
        q=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        n=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        inp=torch.cat((n,q[:,None,:].expand_as(n)),-1)
        weights, delta = self.attend(z,n,q,question & mask,num_mask)
        return dict(eligible_logits=(self.eligible(inp).squeeze(-1)+delta).masked_fill(~num_mask,-1e9),
                    direct_logits=self.direct(inp).squeeze(-1).masked_fill(~num_mask,-1e9),intent_logits=self.intent(q),
                    eligibility_attention_weights=weights,eligibility_attention_delta=delta)
