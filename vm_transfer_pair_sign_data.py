"""Exact V15 rows plus V16 training-only signed pair descriptors.

The ordered raw rows and frame/plan targets are unchanged. A descriptor lists
only verified cross-sibling sign reversals or true stable unrelated events;
older parents are deliberately ineligible even if some happen to contrast.
"""
from collections import Counter
from vm_transfer_signed_exchange_data import TOKEN, training_rows as _source_rows


def _lex(row):
    text = row["text"]
    return TOKEN.findall(text.lower())


def _digit_tokens(tokens):
    return [(i, int(t)) for i, t in enumerate(tokens) if t.isdigit()]


def _actors(row, tokens, role, number):
    return tuple(tokens[i] for i in row["frame_targets"][role][number])


def training_data(seed, parents=256):
    """Return unchanged V15 rows and corresponding ordered parent descriptors.

    Descriptor keys: parent, left, right, active, triples. Left/right are
    zero-based raw row indices; triple fields are zero-based chronological
    event slot, left sign, right sign. The first parents//2 are inactive.
    """
    rows = _source_rows(seed, parents)
    assert len(rows) == 2*parents
    descriptors = []
    parent_ids = set()
    for k, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        parent = a["parent"]
        assert b["parent"] == parent and parent not in parent_ids and a["id"] != b["id"]
        parent_ids.add(parent)
        active = k >= parents//2
        triples = []
        if active:
            assert a["status"] == b["status"] == "unique" and a["answer"] != b["answer"]
            assert a["text"].rsplit(". ",1)[1] == b["text"].rsplit(". ",1)[1]
            x,y = _lex(a),_lex(b)
            dx,dy = _digit_tokens(x),_digit_tokens(y)
            assert dx == dy and len(dx) == 5 and Counter(x) == Counter(y)
            p,q = a["plan"],b["plan"]
            assert p[::2] == q[::2] and len(set(p[::2])) == 3
            ai = tuple(x[i] for i in a["frame_targets"]["question"])
            bi = tuple(y[i] for i in b["frame_targets"]["question"])
            assert ai and bi and len(set(ai+bi)) == 1
            who = ai[0]
            for event in range(2):
                sign_idx, number = 1+2*event, p[2+2*event]
                left_sign,right_sign = p[sign_idx],q[sign_idx]
                src_x,dst_x = (_actors(a,x,role,number) for role in ("source","target"))
                src_y,dst_y = (_actors(b,y,role,number) for role in ("source","target"))
                assert all(len(span)==1 for span in (src_x,dst_x,src_y,dst_y))
                assert src_x!=dst_x and src_y!=dst_y and dx[number][1]>0
                assert (left_sign,right_sign) == (
                    int(who in dst_x)-int(who in src_x),
                    int(who in dst_y)-int(who in src_y),
                )
                if left_sign == -right_sign and left_sign in (-1,1):
                    assert (src_x,dst_x) == (dst_y,src_y)
                    triples.append((event,left_sign,right_sign))
                elif left_sign == right_sign == 0:
                    assert (src_x,dst_x) == (src_y,dst_y)
                    triples.append((event,0,0))
                else:
                    assert left_sign == right_sign and (src_x,dst_x) == (src_y,dst_y)
            assert any(l!=r for _,l,r in triples)
        descriptors.append(dict(parent=parent,left=2*k,right=2*k+1,active=active,triples=tuple(triples)))
    return rows,descriptors


def training_rows(seed, parents=256):
    return _source_rows(seed,parents)


def training_pairs(seed, parents=256):
    return training_data(seed,parents)[1]
