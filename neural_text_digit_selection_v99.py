"""Shared scratch language predictor for min/max, eligible values and direct selection."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from neural_gsm8k_two_step_planner import Model as Base, WIDTH, collate as base_collate
from neural_transfer_story import tokenize

MAX_DIGIT_WIDTH=12
INTENTS=('min','max')


def number_strings(text):
    words,indices,*_=tokenize(text)
    out=[words[i] for i in indices]
    if any(not s.isascii() or not s.isdigit() or len(s)>MAX_DIGIT_WIDTH for s in out):
        raise ValueError('expected at most 12 plain decimal digits')
    return out


def collate(texts):
    texts=list(texts);data=base_collate(texts);nums=[number_strings(t) for t in texts]
    width=max(1,max((len(s) for row in nums for s in row),default=0))
    digits=torch.zeros((*data['num_pos'].shape,width),dtype=torch.long)
    used=torch.zeros_like(digits,dtype=torch.bool)
    magnitude=torch.zeros_like(data['num_pos'],dtype=torch.float32)
    for i,row in enumerate(nums):
        if len(row)!=int(data['num_mask'][i].sum()):
            raise ValueError('physical numeral mismatch')
        for j,s in enumerate(row):
            digits[i,j,-len(s):]=torch.tensor([ord(c)-48 for c in s])
            used[i,j,-len(s):]=True
            magnitude[i,j]=math.log1p(int(s))/math.log(10**MAX_DIGIT_WIDTH)
    return dict(data,number_digits=digits,number_digit_mask=used,number_magnitude=magnitude)


class Model(Base):
    def __init__(self):
        super().__init__('ordered')
        del self.pointer,self.ops
        self.numeric_digit=nn.Embedding(10,8)
        self.numeric_features=nn.Linear(18,WIDTH)
        self.eligible=nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,1))
        self.direct=nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,1))
        self.intent=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,2))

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
        return dict(eligible_logits=self.eligible(inp).squeeze(-1).masked_fill(~num_mask,-1e9),
                    direct_logits=self.direct(inp).squeeze(-1).masked_fill(~num_mask,-1e9),intent_logits=self.intent(q))


TextDigitSelectionModel=Model
