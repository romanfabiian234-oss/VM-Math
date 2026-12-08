"""Frame roles factored into temporal membership and shared signed evidence."""
from __future__ import annotations

import torch
from torch import nn

from neural_transfer_story_frames import Model as _Frames, collate, choose

MEMBERSHIP_LABELS=("other","opening","event1","event2")
SIGN_LABELS=(-1,0,1)


def compose_role_logits(membership_logits,sign_logits,num_mask=None):
    """Joint log probabilities in original 8-way roles, exact normalization."""
    if (membership_logits.shape[:-1]!=sign_logits.shape[:-1]
            or membership_logits.shape[-1]!=4 or sign_logits.shape[-1]!=3):
        raise ValueError("expected matching four-stage and three-sign tensors")
    stage=membership_logits.log_softmax(-1)
    sign=sign_logits.log_softmax(-1)
    joint=torch.cat((stage[...,:2],stage[...,2:3]+sign,stage[...,3:4]+sign),-1)
    if num_mask is not None:
        joint=joint.masked_fill(~num_mask[...,None],-1e9)
    return joint


class Model(_Frames):
    """Exactly the same topology in both auxiliary-vs-detached arms.

    No extra interaction: sign logits are genuinely shared across stages,
    ensuring that the control isolates loss supervision, not capacity.
    """
    def __init__(self,arm="factorized"):
        super().__init__(arm)
        self.roles[-1]=nn.Linear(self.roles[-1].in_features,7)

    def forward(self,**batch):
        out=super().forward(**batch)
        raw=out["role_logits"]
        membership,sign=torch.split(raw,(4,3),dim=-1)
        composed=compose_role_logits(membership,sign,batch["num_mask"])
        return {**out,"role_logits":composed,"membership_logits":membership,
                "stage_logits":membership,"sign_logits":sign}


TransferFactorizedModel=Model
