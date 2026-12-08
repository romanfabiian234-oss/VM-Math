"""Descriptive v1/v2 raw-language shift; no predictions, weights or v3 panel."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics
import time

import vm_neural_transfer_story_data as v1
import vm_neural_transfer_story_expanded_data as v2

ROOT = Path(__file__).resolve().parent
HELD = (
    "vm_neural_transfer_story_independent.json",
    "vm_neural_transfer_story_expanded_independent.json",
)
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
NEG = re.compile(r"\b(?:no|not|never|neither|nor|without|unknown|unconfirmed)\b|n't\b")
ALIAS = re.compile(r"\b(?:alias|dubbed|nicknamed|called|labeled|labelled|known as|also called)\b")


def norm(text):
    return text.lower().replace("’", "'").replace("‘", "'")


def tokens(text):
    return tuple(WORD.findall(norm(text)))


def lexical(text):
    return tuple(t for t in tokens(text) if not t.isdigit())


def masked(text):
    return tuple("#" if t.isdigit() else t for t in tokens(text))


def trigrams(ts):
    return set(zip(ts, ts[1:], ts[2:]))


def summary(xs):
    if not xs:
        return None
    return {"min": min(xs), "median": statistics.median(xs), "mean": statistics.fmean(xs), "max": max(xs)}


def inspect(rows):
    raw = [r["text"] for r in rows]
    lex = [lexical(t) for t in raw]
    masks = [masked(t) for t in raw]
    vocab = set().union(*map(set, lex))
    tri = set().union(*map(trigrams, lex))
    plans = [r["plan"] for r in rows if r["plan"] is not None]
    parent = defaultdict(list)
    for row, ls in zip(rows, lex):
        parent[row["parent"]].append(Counter(ls))
    return {
        "rows": len(rows), "parents": len(parent),
        "families": dict(Counter(r["family"] for r in rows)),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "row_field_sets": sorted({",".join(sorted(r)) for r in rows}),
        "word_types": len(vocab), "lexical_trigram_types": len(tri),
        "digit_masked_trigram_types": len(set().union(*map(trigrams, masks))),
        "exact_duplicate_rows": len(raw)-len(set(raw)),
        "digit_masked_duplicate_rows": len(raw)-len(set(masks)),
        "token_count": summary(list(map(len, masks))),
        "digit_count": summary([t.count("#") for t in masks]),
        "digit_token_positions_first": summary([t.index("#") for t in masks if "#" in t]),
        "digit_token_positions_last": summary([len(t)-1-t[::-1].index("#") for t in masks if "#" in t]),
        "plan_initial_digit_index": dict(Counter(p[0] for p in plans)),
        "plan_event1_digit_index": dict(Counter(p[2] for p in plans)),
        "plan_event2_digit_index": dict(Counter(p[4] for p in plans)),
        "plan_reverse_printed_events": sum(p[2]>p[4] for p in plans),
        "plan_neutral_event": sum(0 in (p[1],p[3]) for p in plans),
        "literal_negation_rows": sum(bool(NEG.search(norm(t))) for t in raw),
        "explicit_alias_marker_rows": sum(bool(ALIAS.search(norm(t))) for t in raw),
        "same_lexical_bag_two_sibling_parents": sum(len(p)==2 and p[0]==p[1] for p in parent.values()),
    }


def compare(train, target):
    source = [r["text"] for r in train]
    test = [r["text"] for r in target]
    ref = set().union(*(set(lexical(t)) for t in source))
    ref_tri = set().union(*(trigrams(lexical(t)) for t in source))
    target_lex = [lexical(t) for t in test]
    types = set().union(*map(set, target_lex))
    tg = set().union(*map(trigrams, target_lex))
    ref_mask = set(map(masked, source))
    src = set(source)
    n_expected = sum(map(len, target_lex))
    n_oov = sum(t not in ref for row in target_lex for t in row)
    return {
        "target_rows": len(test), "oov_word_types": len(types-ref), "target_word_types": len(types),
        "oov_token_occurrences": n_oov, "lexical_token_occurrences": n_expected,
        "oov_token_rate_micro": n_oov/n_expected if n_expected else None,
        "oov_token_rate_per_row": summary([sum(t not in ref for t in row)/len(row)
                                           for row in target_lex if row]),
        "target_lexical_trigram_types": len(tg), "unseen_lexical_trigram_types": len(tg-ref_tri),
        "exact_match_rows": sum(t in src for t in test),
        "digit_masked_match_rows": sum(masked(t) in ref_mask for t in test),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--out", type=Path, required=True, help="output JSON path or directory")
    p.add_argument("--threads", type=int, default=1, help="serial audit, only 1 supported")
    a = p.parse_args()
    if a.threads != 1:
        p.error("the standard-library audit is serial; --threads must be 1")
    started = time.process_time()
    rows = {"v1_train": v1.training_rows(a.seed), "v2_train": v2.training_rows(a.seed),
            "v1_dev": v1.development_rows(900+a.seed), "v2_dev": v2.development_rows(900+a.seed)}
    rows.update({f"v{i+1}_held": json.loads((ROOT/"tests"/"fixtures"/file).read_text())["rows"]
                 for i,file in enumerate(HELD)})
    cross = {f"{source}:{target}": compare(rows[source], rows[target])
             for source in ("v1_train","v2_train") for target in rows if not target.endswith("_train")}
    result = {
        "seed": a.seed, "dev_seed": 900+a.seed, "threads": 1,
        "results": {"datasets": {name: inspect(rs) for name,rs in rows.items()}, "comparisons": cross},
        "limitations": [
            "Raw-text covariate/scope diagnosis only; no model output, inference or error attribution.",
            "ASCII English lexical tokens with apostrophe normalization; trigrams remove digit tokens and ignore punctuation.",
            "Masked duplicates replace each digit token by # and fold punctuation/case; not paraphrase equivalence.",
            "Negation and alias counts reflect only explicit word markers, not coverage of logical negation or actor aliasing.",
            "Plan index 0-based over digit tokens; plan metrics limited to answerable rows.",
        ],
        "cpu_seconds": time.process_time()-started,
    }
    out = a.out if a.out.suffix == ".json" else a.out/"result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
