"""A shared neural encoder rereads either the final query or the whole story."""
import torch
from torch import nn
from torch.nn import functional as F

from learned_gsm_baseline import Q
from learned_operation_triplets import OperationTriplets
from train_factor_planner import encode_packed


class QueryRereader(OperationTriplets):
    def __init__(self,vocab,mode):
        if mode not in ("whole","query"):
            raise ValueError("unknown reread scope")
        super().__init__(len(vocab),True,True)
        self.reread_mode=mode
        self.period=vocab.index(".")
        self.query_mark=vocab.index("?")
        self.exclamation=vocab.index("!") if "!" in vocab else -1
        self.digits=tuple(i for i,w in enumerate(vocab) if len(w)==1 and w in "0123456789")
        d=self.emb.embedding_dim
        self.query_key=nn.Linear(d,d)
        self.query_number=nn.Linear(d,d)
        self.query_pool_delta=nn.Linear(d,d,bias=False)
        self.query_bank_delta=nn.Linear(d,d,bias=False)
        nn.init.zeros_(self.query_pool_delta.weight)
        nn.init.zeros_(self.query_bank_delta.weight)

    def scope_tokens(self,tok):
        if self.reread_mode=="whole":
            return tok
        visible=tok.ne(0)
        col=torch.arange(tok.shape[1],device=tok.device)[None,:]
        last=(col*visible).amax(-1,keepdim=True)
        ask=(col*tok.eq(self.query_mark)).amax(-1,keepdim=True)
        end=torch.where(ask>0,ask,last)
        d=torch.isin(tok,tok.new_tensor(self.digits))
        decimal=F.pad(d[:,:-1],(1,0))&F.pad(d[:,1:],(0,1))
        breaks=(tok.eq(self.period)&~decimal)|tok.eq(self.exclamation)|tok.eq(self.query_mark)
        start=(col*(breaks&(col<end))).amax(-1,keepdim=True)
        ok=(start>0)&(end-start>=3)
        physical=(start+col).clamp(0,tok.shape[1]-1)
        compact=tok.gather(1,physical).masked_fill(col>end-start,0)
        compact[:,0]=Q
        return torch.where(ok,compact,tok)

    def planner_context(self,tok,positions,valid):
        pool,bank,_=super().planner_context(tok,positions,valid)
        text=self.scope_tokens(tok)
        _,cue=encode_packed(self.enc,self.emb(text),text)
        note=self.query_key(cue)[:,None]
        interaction=torch.tanh(self.query_number(bank)+note)
        return pool+self.query_pool_delta(cue),bank+self.query_bank_delta(interaction),None
