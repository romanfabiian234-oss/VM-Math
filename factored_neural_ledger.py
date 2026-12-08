"""Neural sign prediction without an unrestricted shortcut around predicted roles."""
import torch
from torch import nn
from torch.nn import functional as F

from learned_neural_ledger import CATEGORIES, SignLedger
from train_factor_planner import encode_packed


class FactoredLedger(SignLedger):
    def __init__(self, vocab, factor):
        super().__init__(len(vocab), True, role_heads=True)
        self.factor = factor
        self.first_entity = vocab.index(CATEGORIES[0])
        self.punctuation = vocab.index(".")
        if tuple(vocab[self.first_entity:self.first_entity+4]) != CATEGORIES:
            raise ValueError("canonical identity contract")
        hidden = self.emb.embedding_dim
        self.target = nn.Linear(hidden, 1)
        self.combine = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, tok, ids, ask, pos, visible, *, return_roles=False):
        if not self.factor:
            return super().forward(tok, ids, ask, pos, visible, return_roles=return_roles)

        state, _ = encode_packed(self.encoder, self.emb(tok)+ask[:, :, None]*self.query_flag, tok)
        role_logits = self.role_head(state)
        role_probs = role_logits.softmax(-1)
        pooled = (state*ask[:, :, None]).sum(1)/ask.sum(1, keepdim=True).clamp_min(1)
        intent_logits = self.intent_head(pooled)
        intent_probs = intent_logits.softmax(-1)

        identity = tok-self.first_entity
        present = identity.ge(0)&identity.lt(4)
        encoded = F.one_hot(identity.clamp(0, 3), 4)*present[:, :, None]
        in_question = ask&present
        pointer = self.target(state).squeeze(-1).masked_fill(~in_question, -1e4).softmax(-1)
        query_identity = torch.einsum("bl,ble->be", pointer*in_question, encoded.to(state.dtype))
        match = (encoded*query_identity[:, None, :]).sum(-1)

        # Locate the sentence of each quantity from visible punctuation, not
        # event-role labels or reference answers. No arithmetic is done here.
        clause = tok.eq(self.punctuation).cumsum(1)
        scope = (clause.gather(1, pos)[:, :, None] == clause[:, None, :])&(
            present[:, None, :]&~ask[:, None, :])&visible[:, :, None]
        any_role = (role_probs[:, None, :, :]*scope[:, :, :, None]).amax(2)
        target_role = (role_probs[:, None, :, :]*(scope*match[:, None, :])[:, :, :, None]).amax(2)
        features = torch.cat((target_role, any_role, intent_probs[:, None, :].expand(-1, pos.shape[1], -1)), -1)
        signs = self.combine(features)
        if not return_roles:
            return signs
        return signs, role_logits, intent_logits
