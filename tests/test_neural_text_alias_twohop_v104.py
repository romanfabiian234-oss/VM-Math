import torch
from neural_text_group_lexical_v102 import Model as V102
from neural_text_alias_twohop_v104 import Model, collate


STORY = "Green trays are called Ruvin seals. Red bins are called Velom pins. Green trays contain 9. Red bins contain 17."
SWAP = "Green trays are called Velom pins. Red bins are called Ruvin seals. Green trays contain 9. Red bins contain 17."
ASK = " Which reading for Ruvin seals is largest?"
ONE = "Red bins contain 12. Which reading is largest?"


def test_lexical_hops_follow_binding_not_direct_overlap():
    a = collate([STORY+ASK, SWAP+ASK, ONE])
    c = collate([STORY+ASK, SWAP+ASK, ONE],"control")
    for k in a.keys() - {"twohop_features"}:
        assert torch.equal(a[k], c[k])
    assert torch.equal(a["lexical_features"][0],a["lexical_features"][1])
    h = a["twohop_features"]
    assert h[0,0,0] > h[0,1,0] and h[1,1,0] > h[1,0,0]
    assert torch.equal(h[0],h[1].flip(0))
    assert torch.equal(h[:2].flip(1),c["twohop_features"][:2])
    assert torch.equal(h[2],c["twohop_features"][2])
    assert h[2].count_nonzero() == 0


def test_zero_gain_and_gradients_in_both_arms():
    models = []
    for cls,arm in ((V102,"active"),(Model,"active"),(Model,"control")):
        torch.manual_seed(37)
        models.append(cls(arm))
    base,active,ctrl = models
    assert all(torch.equal(v,ctrl.state_dict()[k]) for k,v in active.state_dict().items())
    packet = collate([STORY+ASK, ONE])
    standard = base(**{k:v for k,v in packet.items() if k!="twohop_features"})
    for arm,model in (("active",active),("control",ctrl)):
        x = collate([STORY+ASK,ONE],arm)
        y = model(**x)
        assert all(torch.equal(v,y[k]) for k,v in standard.items())
        y["eligible_logits"][x["num_mask"]].sum().backward()
        assert model.twohop_gain.grad.abs() > 0
        with torch.no_grad():
            model.twohop_gain.fill_(1.)
        model.zero_grad()
        after = model(**x)
        after["eligible_logits"][x["num_mask"]].sum().backward()
        assert all(v.grad.abs().sum() > 0 for v in model.twohop_projection.parameters())
        assert not after["twohop_delta"][1].any()
        assert torch.equal(after["intent_logits"], standard["intent_logits"])
        assert torch.equal(after["direct_logits"], standard["direct_logits"])
