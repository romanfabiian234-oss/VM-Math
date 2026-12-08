import torch

from neural_text_digit_selection_v99 import Model as V99
from neural_text_group_lexical_v102 import Model, collate


TEXTS = ("Red jars held 2; blue cups held 17. Which red jars were smallest?",
         "Boxes contain 7. Which boxes are smallest?")


def test_control_realigns_only_features_and_preserves_padding():
    a, b = collate(TEXTS), collate(TEXTS, "control")
    for key in a.keys() - {"lexical_features"}:
        assert torch.equal(a[key], b[key])
    x, y = a["lexical_features"], b["lexical_features"]
    assert x[0,0,2] > x[0,1,2]
    assert torch.equal(x[0].flip(0), y[0])
    assert torch.equal(x[1], y[1])
    assert not x[1,1].any()


def test_v99_parity_and_gradients_in_both_arms():
    models = []
    for cls, args in ((V99,()), (Model,("active",)), (Model,("control",))):
        torch.manual_seed(37)
        models.append(cls(*args))
    base, active, ctrl = models
    assert all(torch.equal(v,ctrl.state_dict()[k]) for k,v in active.state_dict().items())
    raw = {k:v for k,v in collate(TEXTS).items() if k != "lexical_features"}
    before = base(**raw)
    for arm, model in (("active",active),("control",ctrl)):
        batch = collate(TEXTS,arm)
        preds = model(**batch)
        assert all(torch.equal(v,preds[k]) for k,v in before.items())
        preds["eligible_logits"][batch["num_mask"]].sum().backward()
        assert model.lexical_gain.grad.abs() > 0
        with torch.no_grad():
            model.lexical_gain.fill_(1.)
        model.zero_grad()
        out = model(**batch)
        out["eligible_logits"][batch["num_mask"]].sum().backward()
        assert all(v.grad.abs().sum() > 0 for v in model.lexical_projection.parameters())
        assert torch.equal(out["direct_logits"],before["direct_logits"])
        assert torch.equal(out["intent_logits"],before["intent_logits"])
        assert not out["lexical_delta"][~batch["num_mask"]].any()
