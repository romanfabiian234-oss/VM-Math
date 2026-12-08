"""Matched, deterministic training paraphrases; labels are never runtime inputs."""
from dataclasses import replace
from hashlib import sha256

from binding_panel import NAME_BANKS, THINGS, split_words
from neural_ledger_panel import quantities

KNOWN_NAMES = set().union(*NAME_BANKS)


def paraphrase_training(pairs, mode):
    if mode not in ("question","both"):
        raise ValueError("unknown paraphrase condition")
    adapted = []
    for a,b in pairs:
        schedule = int.from_bytes(sha256(a.body.encode()).digest()[:8],"little")
        if schedule % 4 == 0:
            adapted.append((a,b))
            continue
        thing, = set(split_words(a.body)).intersection(THINGS)
        events = []
        for i,((source,dest),x) in enumerate(zip(a.roles,quantities(a),strict=True)):
            if dest is None:
                forms = (f"{x} {thing} in stock at the start were owned by {source}.",
                         f"The stock kept by {source} had an opening supply of {x} {thing}.")
            else:
                forms = (f"By {source}, {x} {thing} were sent to {dest}.",
                         f"The shipment from {source} to {dest} had {x} {thing}.",
                         f"{source} sent to {dest} the shipment of {x} {thing} from stock.")
            events.append(forms[(schedule//(i+1))%len(forms)])
        story = " ".join(events) if mode=="both" else a.body
        def query(r):
            name, = set(split_words(r.ask)).intersection(KNOWN_NAMES)
            forms = ((f"Count the {thing} remaining in the stock kept by {name}.",
                      f"Work out the total {thing} in the stock that {name} does have now."),
                     (f"Count the {thing} delivered to the stock of {name}.",
                      f"Work out the total {thing} received by {name}."),
                     (f"Count the {thing} sent from the stock of {name}.",
                      f"Work out the total {thing} delivered by {name}."))
            return replace(r,body=story,ask=forms[r.intent][(schedule>>20)&1])
        adapted.append((query(a),query(b)))
    return adapted


def direction_pairs(seed, size, lengths):
    """Held counterfactuals with one changed word and identical person/story."""
    from neural_ledger_panel import ledger_pairs
    pool = ledger_pairs(seed,size*2,lengths,names=True,phrases=True,
                        structural=True,matched_atoms=True,recomposed=True)
    rows = []
    for a,_ in pool:
        n = quantities(a)
        thing, = set(split_words(a.body)).intersection(THINGS)
        for target,_ in a.roles[:4]:
            incoming = tuple(int(dest==target) for _,dest in a.roles)
            outgoing = tuple(int(dest is not None and src==target) for src,dest in a.roles)
            x = sum(v*s for v,s in zip(n,incoming,strict=True))
            y = sum(v*s for v,s in zip(n,outgoing,strict=True))
            if x>0 and y>0 and x!=y:
                q = f"How many {thing} were delivered {{}} the stock of {target}?"
                rows.append((replace(a,ask=q.format("to"),signs=incoming,answer=x,intent=1),
                             replace(a,ask=q.format("from"),signs=outgoing,answer=y,intent=2)))
                break
        if len(rows)==size:
            return rows
    raise ValueError("not enough contrastive held stories")
