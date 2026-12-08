"""Small tree policy. Both arms decode prefix; only the state route changes."""
from collections import Counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

from learned_gsm_baseline import Q,UNK,tokens
from learned_trace_planner import LIMIT,MENTIONS
from neural_trace_corpus import mentions
from train_constant_planner import CORE


LEAF=4
START=5
CAP=8


def train_vocab(questions):
    freqs=Counter(t for item in questions for t in tokens(item))
    return ["<pad>","<unknown>","<question>"]+[s for s,c in sorted(freqs.items(),key=lambda kv:(-kv[1],kv[0]))[:4093]
                                               if s not in {"<pad>","<unknown>","<question>"}]


def pack_question(question,dictionary):
    return ([Q]+[dictionary.get(w,UNK) for w in tokens(question)],
            [1+len(tokens(question[:s])) for (s,_),_ in mentions(question,words=True)])


def prefix(tree):
    nodes=[]
    def walk(t,par,side):
        self_id=1+len(nodes)
        if t[0]=="number":
            nodes.append((LEAF,t[1],par,side))
        else:
            nodes.append((t[1],(),par,side))
            walk(t[2],self_id,1)
            walk(t[3],self_id,2)
    walk(tree,0,0)
    return nodes


def batch_inputs(items):
    n=len(items)
    longest=max(len(x) for x,_ in items)
    x=np.zeros((n,longest),np.int64)
    pos=np.zeros((n,MENTIONS),np.int64)
    vis=np.zeros((n,MENTIONS),bool)
    for i,(ss,ll) in enumerate(items):
        if not 2<=len(ll)<=MENTIONS or max(ll)>=len(ss): raise ValueError("out of visible scope")
        x[i,:len(ss)]=ss
        pos[i,:len(ll)]=ll
        vis[i,:len(ll)]=True
    return tuple(torch.from_numpy(v) for v in (x,pos,vis))


def batch_targets(rows):
    n=len(rows)
    length=max(len(s) for s in rows)
    op=np.full((n,length),-100,np.int64)
    mask=np.zeros((n,length,MENTIONS),bool)
    parents=np.zeros((n,length),np.int64)
    roles=parents.copy()
    for i, seq in enumerate(rows):
        for j,(g,ll,parent,side) in enumerate(seq):
            if not 0<=parent<=j: raise ValueError("future parent")
            op[i,j]=g
            mask[i,j,list(ll)]=True
            parents[i,j]=parent
            roles[i,j]=side
    return tuple(torch.from_numpy(z) for z in (op,mask,parents,roles))


class GoalTree(nn.Module):
    def __init__(self,n_vocab,route,d=64):
        super().__init__()
        if route not in ("previous","parent") or d%2: raise ValueError("invalid route/width")
        self.route=route
        self.d=d
        self.embed=nn.Embedding(n_vocab,d,padding_idx=0)
        self.number_flag=nn.Parameter(torch.zeros(d))
        self.encoder=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.kind=nn.Embedding(6,d)
        self.side=nn.Embedding(3,d)
        self.initial=nn.Linear(d,d)
        self.text_key=nn.Linear(d,d,bias=False)
        self.text_query=nn.Linear(d,d,bias=False)
        self.number_key=nn.Linear(d,d,bias=False)
        self.number_query=nn.Linear(d,d,bias=False)
        self.cell=nn.GRUCell(d*3,d)
        self.operator=nn.Linear(d,5)

    def encode(self,token,positions,valid):
        seen=token.ne(0)
        idx=torch.arange(len(token))
        flags=torch.zeros_like(token)
        flags[idx[:,None].expand_as(positions)[valid],positions[valid]]=1
        emb=self.embed(token)+flags[:,:,None]*self.number_flag
        hidden,pool=self.encoder(pack_padded_sequence(emb,seen.sum(-1).cpu(),batch_first=True,enforce_sorted=False))
        states,_=pad_packed_sequence(hidden,batch_first=True,total_length=token.shape[1])
        root=self.initial(pool.transpose(0,1).reshape(len(token),self.d)).tanh()
        return (states,self.text_key(states),seen,self.number_key(states[idx[:,None],positions]),valid),root

    def step(self,context,h,trigger,roles):
        text,keys,seen,numbers,valid=context
        role=self.side(roles)
        q=self.text_query(h+role)
        s=torch.bmm(keys,q.unsqueeze(2)).squeeze(2)/self.d**.5
        view=torch.bmm(s.masked_fill(~seen,-1e4).softmax(-1).unsqueeze(1),text).squeeze(1)
        h=self.cell(torch.cat((view,self.kind(trigger),role),-1),h)
        j=self.operator(h)
        p=torch.bmm(numbers,self.number_query(h).unsqueeze(2)).squeeze(2)/self.d**.5
        return h,j,p.masked_fill(~valid,-1e4)

    def supervised(self,token,positions,valid,op,parents,roles):
        context,h=self.encode(token,positions,valid)
        b=len(token);idx=torch.arange(b)
        states=[h]; actions=torch.cat((torch.full((b,1),START),op.clamp_min(0)),1)
        logits=[];pointers=[]
        for j in range(op.shape[1]):
            origin=parents[:,j] if self.route=="parent" else torch.full((b,),j)
            h,c,l=self.step(context,torch.stack(states,1)[idx,origin],actions[idx,origin],roles[:,j])
            states.append(h);logits.append(c);pointers.append(l)
        return torch.stack(logits,1),torch.stack(pointers,1)

    @torch.inference_mode()
    def free(self,token,positions,visible,*,repeat_penalty=0.):
        context,start=self.encode(token,positions,visible)
        b=len(token)
        stack=[[(0,0)] for _ in range(b)]
        trace=[[] for _ in range(b)]
        states=[start]
        actions=[torch.full((b,),START)]
        counts=[0]*b
        if not 0.<=repeat_penalty<=1.: raise ValueError("bounded repeat diagnostic")
        used=torch.zeros_like(visible)
        idx=torch.arange(b)
        for j in range(2*CAP+1):
            if not any(stack): break
            ids=[s.pop() if s else (0,0) for s in stack]
            live=[bool(k[1]) or j==0 for k in ids]
            route=torch.tensor([i if self.route=="parent" else j for i,_ in ids])
            role=torch.tensor([r for _,r in ids])
            prev=torch.stack(actions,1)[idx,route]
            h,o,l=self.step(context,torch.stack(states,1)[idx,route],prev,role)
            if repeat_penalty:
                l=l-repeat_penalty*used
            chosen=o.argmax(-1)
            if j==0:
                chosen=o[:,:4].argmax(-1)
            for k,live_k in enumerate(live):
                if not live_k:
                    continue
                if counts[k]==CAP: chosen[k]=LEAF
                v=int(chosen[k])
                pos=int(l[k].argmax()) if v==LEAF else None
                trace[k].append((v,pos))
                if repeat_penalty and pos is not None:
                    used[k,pos]=True
                if v!=LEAF:
                    counts[k]+=1
                    stack[k].extend(((j+1,2),(j+1,1)))
            states.append(h);actions.append(chosen)
        if any(stack):
            raise RuntimeError("grammar exceeded fixed inference budget")
        return trace


def loss(op,pointer,k,allow):
    main=F.cross_entropy(op.transpose(1,2),k,reduction="none")
    main=(main.sum(-1)/(k>=0).sum(-1).clamp_min(1)).mean()
    ground=(k==LEAF)
    z=pointer.logsumexp(-1)-pointer.masked_fill(~allow,-1e4).logsumexp(-1)
    return main+1.2*((z*ground).sum(-1)/ground.sum(-1).clamp_min(1)).mean()


def unroll(prefix_nodes):
    trace=[]
    def visit(i):
        g,k=prefix_nodes[i]
        if g==LEAF: return k,i+1,("number",(k,))
        l,j,a=visit(i+1)
        r,n,b=visit(j)
        pos=CORE+len(trace)
        trace.append((g,l,r))
        return pos,n,("operator",g,a,b)
    _,n,tree=visit(0)
    if not n==len(prefix_nodes) or not 1<=len(trace)<=CAP:
        raise ValueError("corrupt decoded tree")
    return trace+[(4,0,0)]*(LIMIT-len(trace)),tree


def tree_match(a,b):
    if a[0]!=b[0] or (a[0]=="operator" and a[1]!=b[1]): return False
    if a[0]=="number": return bool(set(a[1]).intersection(b[1]))
    return (tree_match(a[2],b[2]) and tree_match(a[3],b[3])) or (
        a[1] in (0,2) and tree_match(a[2],b[3]) and tree_match(a[3],b[2]))
