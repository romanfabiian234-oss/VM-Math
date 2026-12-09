"""Count natural TRAIN-only DROP question contrasts with a unique numeral pointer."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from screen_drop_role_source import SOURCE_SHA, article, normalized
from learned_gsm_baseline import tokens

MIN = frozenset('fewest least lowest smallest shortest earliest minimum'.split())
MAX = frozenset('most highest largest longest latest maximum greatest'.split())
DIGITS = re.compile(r"(?<![\w.,])(?:0|[1-9][0-9]{0,11})(?![\w]|[.,]\d)")
PLAIN = re.compile(r"0|[1-9][0-9]{0,11}")


def direction(question):
    words=set(re.findall(r"[a-z]+",question.casefold()))
    lo,hi=bool(words&MIN),bool(words&MAX)
    return int(hi) if lo!=hi else None


def mine(train,dev):
    dev_articles={article(x.get('wiki_url')) for x in dev.values()}
    dev_text={normalized(x['passage']) for x in dev.values()}
    tally=Counter()
    strata=Counter()
    articles=Counter()
    pair_articles=Counter()
    exact_candidate_bodies=set()
    digest=sha256()
    for pid,p in sorted(train.items()):
        title=article(p.get('wiki_url'))
        text=p['passage']
        nums=[int(m[0]) for m in DIGITS.finditer(text)]
        words=len(tokens(text))
        if not title or title in dev_articles or normalized(text) in dev_text or not 3<=len(nums)<=32 or words>512:
            continue
        candidates=[]
        for q in p['qa_pairs']:
            target=q['answer']
            value=target.get('number')
            d=direction(q['question'])
            if d is None or not value or not PLAIN.fullmatch(value) or target.get('spans') or any(target.get('date',{}).values()):
                continue
            v=int(value)
            if nums.count(v)!=1:
                continue
            nonglobal=v!=(max(nums) if d else min(nums))
            candidates.append((q['query_id'],d,nums.index(v),nonglobal))
            tally['questions']+=1
            tally['not_global_extreme']+=nonglobal
        if not candidates:
            continue
        tally['passages_with_candidates']+=1
        articles[title]+=1
        exact_candidate_bodies.add(normalized(text))
        for a,b in combinations(candidates,2):
            if a[1]!=b[1] or a[2]==b[2]:
                continue
            if not (a[3] or b[3]):
                continue
            tally['same_direction_distinct_target_pairs']+=1
            pair_articles[title]+=1
            tally['both_nonglobal']+=a[3] and b[3]
            strata['max' if a[1] else 'min']+=1
            digest.update(json.dumps([pid,a,b],separators=(',',':')).encode()+b'\n')
    return dict(counts=tally,pair_strata=strata,articles=len(articles),
                distinct_normalized_candidate_bodies=len(exact_candidate_bodies),
                most_frequent_passage_url_count=max(articles.values(),default=0),
                distinct_pair_urls=len(pair_articles),
                most_frequent_pair_url_count=max(pair_articles.values(),default=0),
                raw_train_urls=len({article(x.get('wiki_url')) for x in train.values()}),
                pair_manifest_sha256=digest.hexdigest(),
                scope='DROP TRAIN only; surface-screened unique answer pointers, not verified semantic groups.')


if __name__=='__main__':
    archive=Path(sys.argv[1])
    if sha256(archive.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('unexpected archive')
    with ZipFile(archive) as z:
        train,dev=(json.loads(z.read(f'drop_dataset/drop_dataset_{s}.json')) for s in ('train','dev'))
    print(json.dumps(mine(train,dev),indent=2))
