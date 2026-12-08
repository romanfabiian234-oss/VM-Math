"""Compose a trained decimal relation cell. This layer does not compare values."""
import torch


def pick(model,digits,prefer):
    """Return earliest index of minimum/maximum by neural pairwise decisions.

    Only the relation cell sees numeric digit tokens. Shape [B,K,W] holds
    zero-padded nonnegative decimals. Preference is a supplied task label
    ('min' or 'max'), not inferred from a textual prompt.
    """
    if prefer not in ('min','max') or digits.ndim!=3 or not digits.shape[0] or not digits.shape[1] or not digits.shape[2]:
        raise ValueError('bad comparison selection contract')
    idx=torch.zeros(digits.shape[0],dtype=torch.long,device=digits.device)
    rows=torch.arange(digits.shape[0],device=digits.device)
    prefer_relation=0 if prefer=='max' else 2
    for j in range(1,digits.shape[1]):
        decision=model(digits[rows,idx],digits[:,j],hard=True)['terminal_logits'].argmax(-1)
        idx=torch.where(decision==prefer_relation,j,idx)
    return idx
