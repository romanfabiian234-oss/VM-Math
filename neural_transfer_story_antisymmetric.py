"""Matched learned sign head with an optional role-reversal equivariance."""
from __future__ import annotations

import torch
from torch import nn

from neural_transfer_story import WIDTH
from neural_transfer_story_factorized import Model as _Factorized, collate, choose

CONTEXT_WIDTH=3*WIDTH
ENDPOINT_WIDTH=2*WIDTH
FEATURE_WIDTH=CONTEXT_WIDTH+2*ENDPOINT_WIDTH+3


def swap_endpoints(features):
    """Exchange latent endpoint vectors and matching probabilities, not text."""
    if features.shape[-1]!=FEATURE_WIDTH:
        raise ValueError("unexpected latent participant feature width")
    context,source,target,source_match,target_match,difference=torch.split(
        features,(CONTEXT_WIDTH,ENDPOINT_WIDTH,ENDPOINT_WIDTH,1,1,1),dim=-1)
    return torch.cat((context,target,source,target_match,source_match,-difference),dim=-1)


def reflect_sign(values):
    if values.shape[-1]!=3:
        raise ValueError("expected [negative,neutral,positive] logits")
    return values.flip(-1)


class _Roles(nn.Module):
    def __init__(self,linear,tanh,out,arm):
        super().__init__()
        self.arm=arm
        self.membership=nn.Sequential(linear,tanh,nn.Linear(out.in_features,4))
        with torch.no_grad():
            self.membership[-1].weight.copy_(out.weight[:4])
            self.membership[-1].bias.copy_(out.bias[:4])
        self.sign=nn.Sequential(nn.Linear(FEATURE_WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,3))

    def sign_pair(self,features):
        """Evaluate both paths even in the free comparator."""
        original=self.sign(features)
        reversed_reflected=reflect_sign(self.sign(swap_endpoints(features)))
        tied=(original+reversed_reflected)*.5
        return original,tied

    def forward(self,features):
        original,tied=self.sign_pair(features)
        sign=tied if self.arm=="tied" else original
        return torch.cat((self.membership(features),sign),-1)


class Model(_Factorized):
    """Same backbone/membership structure and sign tensor dimensions across arms."""
    def __init__(self,arm="tied"):
        if arm not in ("tied","free"):
            raise ValueError("arm must be tied or free")
        super().__init__(arm)
        a,b,c=self.roles
        if a.in_features!=FEATURE_WIDTH:
            raise ValueError("upstream FrameModel feature convention changed")
        self.roles=_Roles(a,b,c,arm)


TransferAntisymmetricModel=Model
