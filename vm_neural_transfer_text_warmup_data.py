"""Question-only lexical warmup and exact marginal-matched shuffled control."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import re

SOURCE_PATH = Path("/tmp/vm-gsm8k-official-train-3101c7d.jsonl")
SOURCE_SHA256 = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
# Same lexical branch as neural_transfer_story.TOKEN, avoiding a Torch import.
_LEX = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def _hash(rows):
    return hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def warmup_rows(seed, max_windows=64000, source=SOURCE_PATH):
    """Return list-valued centers, contexts, shuffled_contexts, and aggregate metadata.

    Four context tokens in linear order: left-far, left-near, right-near,
    right-far, drawn after removing all nonlexical matches. Question-balanced
    round-robin sampling uses a seeded non-repeating sequence of offsets for
    each document. No reserved splits, answers, labels or operation traces.
    """
    if type(max_windows) is not int or not 1 <= max_windows <= 64000:
        raise ValueError("max_windows must be within 1..64000")
    blob = Path(source).read_bytes()
    if hashlib.sha256(blob).hexdigest() != SOURCE_SHA256:
        raise ValueError("source is not the pinned official GSM8K TRAIN artifact")
    rng = Random(f"gsm8k-question-radius2-sample/v1/{seed}")
    docs = [_LEX.findall(json.loads(line)["question"].lower().replace("’","'"))
            for line in blob.splitlines()]
    active = [i for i, d in enumerate(docs) if len(d)>=5]
    rng.shuffle(active)
    offsets = [list(range(2,len(d)-2)) for d in docs]
    for i in active:
        rng.shuffle(offsets[i])
    source_total = sum(map(len,offsets))
    origins, centers, contexts = [], [], []
    while active and len(centers) < max_windows:
        keep = []
        for i in active:
            j = offsets[i].pop()
            seq = docs[i]
            origins.append(i)
            centers.append(seq[j])
            contexts.append((seq[j-2],seq[j-1],seq[j+1],seq[j+2]))
            if len(centers)>=max_windows:
                break
            if offsets[i]:
                keep.append(i)
        active=keep
    by_origin = {}
    for idx, i in enumerate(origins):
        by_origin.setdefault(i,[]).append(idx)
    shuffle = Random(f"gsm8k-question-radius2-control/v1/{seed}")
    blocks=list(by_origin.values())
    shuffle.shuffle(blocks)
    for block in blocks:
        shuffle.shuffle(block)
    ix=[p for block in blocks for p in block]
    largest=max(map(len,blocks))
    n=len(ix)
    if n<2*largest or n<2:
        raise ValueError("insufficient cross-document windows to construct matched control")
    shift=shuffle.randint(largest,n-largest)
    donors=[-1]*n
    for j,receptor in enumerate(ix):
        donor=ix[(j+shift)%n]
        assert origins[receptor]!=origins[donor]
        donors[receptor]=donor
    assert len(set(donors))==n
    shuffled_contexts=[contexts[i] for i in donors]
    assert Counter(contexts)==Counter(shuffled_contexts)
    metadata={
        "source_sha256":SOURCE_SHA256,"seed":seed,"source_rows":len(docs),
        "source_possible_windows":source_total,"selected_windows":n,
        "selected_questions":len(by_origin),"max_windows_one_question":largest,
        "center_types":len(set(centers)),
        "context_word_types":len({w for row in contexts for w in row}),
        "distinct_ordered_contexts":len(set(contexts)),
        "center_sha256":_hash(centers),
        "true_pair_sha256":_hash(list(zip(centers,contexts))),
        "shuffled_pair_sha256":_hash(list(zip(centers,shuffled_contexts))),
        "same_question_control_rows":0,
        "identical_context_value_control_rows":sum(a==b for a,b in zip(contexts,shuffled_contexts)),
        "identical_observed_pair_rows":sum(a==b for a,b in zip(contexts,shuffled_contexts)),
        "notes":"Cross-question permutation preserves exact center and ordered four-token context marginals. Some identical context values recur across distinct questions; not force-excluded.",
    }
    return {"centers":centers,"contexts":contexts,"shuffled_contexts":shuffled_contexts,"metadata":metadata}
