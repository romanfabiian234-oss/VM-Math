"""Counterfactual test of true identity edges vs repeated-token flags.
Both actors are named before and after the mathematical scene. Every inner
actor word now has a previous AND next occurrence. Swapping actors inside
a directed comparison changes pointer identities, not repeat flags.
The neutral control mentions two other people with identical padding lengths.
"""
from itertools import product
from collections import Counter
import d12xa_owner_stories as A
import d12xa_owner_net as O
import torch
import numpy as np
M=A.M
def build(styles,mode,start_bit=None,end_bit=None,rename=0,base=48,delta=3):
    if mode=='bare':return A.records(styles,rename,base,delta)
    if mode not in ('neutral','balanced'):raise ValueError('mode')
    rows=[]
    for index,r in enumerate(A.records(styles,rename,base,delta)):
        prompt,actor=A.narrative(r['style'],r['known_slot'],r['kind'],r['inverse'],rename,base,delta)
        names=next(p for p in A.PAIRS if actor in p)
        # Switch each order independently of inverse direction. All 4 order
        # combinations occur equally often on the canonical training pairs.
        j=index//2
        b=(j//2+j//8)%2 if start_bit is None else start_bit
        c=(j+j//4)%2 if end_bit is None else end_bit
        if mode=='neutral':names=('Olivia','Kareem')
        first=f'{names[b]} and {names[1-b]} attended. '
        last=f' {names[c]} and {names[1-c]} signed.'
        _,(t,ns)=A.S.U.normalize(first+prompt+last)
        pre=M.encode(t)
        assert ns==r['ns']and t[5:-5]==r['t']and len(t)==len(r['t'])+10
        locations=tuple(x+5 for x in r['owner'])
        assert pre.after[locations[0]]==locations[1]
        rows.append(dict(r,t=t,owner=locations,opening=b,closing=c))
    return rows
def pack(ts,channel):
    x,neigh,slot,ind=O.pack(ts,'plain')
    if channel not in ('full','flags','edges','neither','permuted'):raise ValueError('channel')
    if channel in ('flags','neither'):neigh[:,4:]=0
    if channel in ('edges','neither'):
        # Last 6 columns are signed numeric-slot positions, the two indicator
        # columns in M.encode precede two immediate-neighbor flags.
        x[:,-10:-8]=0
    if channel=='permuted':
        # Pairwise edge swaps preserve the positions with any forward/backward
        # link, all directions and inverse consistency. No cross-row edges.
        for row in ind:
            links=[(a,int(neigh[a,5]))for a in row.tolist()if a and int(neigh[a,5])]
            used=set()
            for i,(a,b)in enumerate(links):
                if i in used:continue
                for k in range(i+1,len(links)):
                    c,d=links[k]
                    if k in used or c>=b or a>=d:continue
                    neigh[a,5]=d;neigh[d,4]=a
                    neigh[c,5]=b;neigh[b,4]=c
                    used.update((i,k));break
    return x,neigh,slot,ind
def verify():
    result={};style=A.TRAIN+A.DEV
    for m in ('bare','neutral','balanced'):
        rows=build(style,m);ts=[r['t']for r in rows]
        g=[M.encode(t)for t in ts]
        z=Counter();result[m]=z
        for a,b in zip(g[::2],g[1::2]):
            z.update(pairs=1,same_vectors=a.vectors==b.vectors,same_links=(a.before,a.after)==(b.before,b.after),same_slots=a.slots==b.slots)
        x,h,s,i=pack(ts,'full')
        x2,h2,s2,i2=pack(ts,'permuted')
        assert torch.equal(x,x2) and torch.equal(s,s2) and torch.equal(i,i2)
        assert torch.equal(h[:,4:].ne(0),h2[:,4:].ne(0))
        assert torch.equal(h[:,4:].ne(0),x[:,-10:-8].bool())
        for row in i2:
            inds=set(row.tolist())
            for j in inds:
                a,b=h2[j,4:].tolist()
                if a:assert a in inds and a<j and h2[a,5]==j
                if b:assert b in inds and j<b and h2[b,4]==j
        z['out_edges']=int(h[:,5].ne(0).sum());z['permuted']=int(h[:,5].ne(h2[:,5]).sum())
        if m=='balanced':
            assert z['same_vectors']==z['pairs']==z['same_slots']and not z['same_links']
            groups=Counter((r['opening'],r['closing'])for r in rows[:128:2])
            assert set(groups.values())=={16}and len(groups)==4
            # Identical input *tensors* in the flags-only control except global
            # offset. Explicitly compare per-item packs with no shared offsets.
            for a,b in zip(ts[::2],ts[1::2]):
                assert all(torch.equal(x,y)for x,y in zip(pack([a],'flags'),pack([b],'flags')))
                assert not torch.equal(pack([a],'full')[1],pack([b],'full')[1])
    return result
