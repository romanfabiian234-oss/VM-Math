"""Actual V79 TRAIN collision audit; identical character grams in both arms."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from math import gcd
import json
from pathlib import Path
import zlib

from vm_gsm8k_grounded_dag_v79 import TOKEN, SOURCE_PATH, training_rows

BASE=2047
KNOWN=1536
OOV=511


def crc(t,n):
    return zlib.crc32(t.encode())%n


def known_ids(counts):
    """Rank lexical types by descending occurrence, then ascending token."""
    ranked=sorted((t for t in counts if any(c.isalpha() for c in t)),
                  key=lambda t:(-counts[t],t))
    return {word:i+1 for i,word in enumerate(ranked[:KNOWN])}


def char_signature(t):
    if not any(c.isalpha() for c in t):
        return ()
    x='^'+t+'$'
    ids=[1+crc(x[j:j+n],BASE) for n in (3,4,5) for j in range(len(x)-n+1)][:40]
    counts=Counter(ids)
    g=gcd(*counts.values()) if counts else 1
    return tuple(sorted((i,n//g) for i,n in counts.items()))


def collision_words(tokens,key):
    bins=defaultdict(set)
    for t in tokens: bins[key(t)].add(t)
    return set().union(*(group for group in bins.values() if len(group)>1)),bins


def census(source=SOURCE_PATH):
    documents=[]
    for r in training_rows(source=source,limit=127,include_division=False):
        tokens=TOKEN.findall(r['prompt'].lower())
        used={n[side][1] for n in r['path'] for side in ('left','right') if n[side][0]=='raw'}
        local=[]
        for i in sorted(used):
            pos=r['numeric_token_indices'][i]
            assert tokens[pos].isdigit()
            local.append(tokens[max(0,pos-3):pos]+tokens[pos+1:pos+4])
        documents.append((tokens,local))
    counts=Counter(t for tokens,_ in documents for t in tokens)
    vocab=known_ids(counts)
    words={t for t in counts if any(c.isalpha() for c in t)}
    lexical=lambda t:t in words
    rare={t for t in words if counts[t]<5}
    frequent=words-rare
    controls={
        'crc2047':lambda t:1+crc(t,BASE),
        'injective1536_plus_reserved511':lambda t:vocab.get(t) or KNOWN+1+crc(t,OOV),
    }
    doc_results={}
    for arm,encoder in controls.items():
        stats=Counter()
        collision,bins=collision_words(counts,encoder)
        lexical_collision,_=collision_words(words,encoder)
        frequent_collision,_=collision_words(frequent,encoder)
        compound,_=collision_words(counts,lambda t:(encoder(t),char_signature(t)))
        stats.update(dict(occupied_buckets=len(bins),
            lexical_types_colliding_any_token=len(collision&words),
            lexical_occ_colliding_any_token=sum(counts[t] for t in collision&words),
            lexical_types_colliding_lexical_only=len(lexical_collision),
            lexical_occ_colliding_lexical_only=sum(counts[t] for t in lexical_collision),
            frequent_types_colliding_another_frequent=len(frequent_collision),
            frequent_occ_colliding_another_frequent=sum(counts[t] for t in frequent_collision),
            frequent_types_colliding_any_token=len(collision&frequent),
            rare_types_colliding_lexical=len(rare&lexical_collision),
            lexical_types_with_same_word_and_char_signature=len(compound&words),
            lexical_occ_with_same_word_and_char_signature=sum(counts[t] for t in compound&words),
            max_distinct_types_in_bucket=max(map(len,bins.values()))))
        for doc,local in documents:
            doc_coll,_=collision_words(doc,encoder)
            stats['documents_having_lexical_collision_within_doc']+=bool(doc_coll&words)
            stats['documents_where_used_numeral_neighbor_collides_within_doc']+=any(
                t in doc_coll and lexical(t) for window in local for t in window)
            for window in local:
                win_coll,_=collision_words(window,encoder)
                stats['used_numeral_windows']+=1
                stats['used_numeral_windows_with_lexical_collision_inside_window']+=bool(win_coll&words)
                for t in window:
                    if lexical(t):
                        stats['local_lexical_occ_total']+=1
                        stats['local_lexical_occ_mapping_to_globally_ambiguous_bucket']+=t in collision
                        stats['local_lexical_occ_colliding_with_distinct_token_in_doc']+=t in doc_coll
        doc_results[arm]=dict(stats)
    return dict(scope='pinned_V79_TRAIN_only',documents=len(documents),
                all_token_types=len(counts),all_token_occ=sum(counts.values()),
                lexical_types=len(words),lexical_occ=sum(counts[t] for t in words),
                frequent_threshold_count=5,frequent_lexical_types=len(frequent),frequent_lexical_occ=sum(counts[t] for t in frequent),
                rare_lexical_types=len(rare),known_lexical_types=len(vocab),
                known_lexical_occ=sum(counts[t] for t in vocab),
                known_vocab_sha256=sha256(json.dumps(vocab,separators=(',',':'),sort_keys=True).encode()).hexdigest(),
                note='Number windows overlap and their lexical occurrences may repeat. Exact mean-char representation is approximated by normalized piece-ID multiplicity (no weights). Known/rare counts only concern this TRAIN corpus, never held/OOD.',
                arms=doc_results)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--source',type=Path,default=SOURCE_PATH)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    args.out.write_text(json.dumps(census(args.source),sort_keys=True,indent=2)+'\n')
