"""V68 exact word/character ID collision census; TRAIN and official V68 dev only."""
import argparse
import ast
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import re
from time import process_time
import zlib

import vm_wordnet_relation_data_v68 as wordnet
import vm_paired_final_goal_data_v61 as original_math
import vm_paired_final_goal_data_v64 as renamed_math

ARCH=Path(__file__).with_name('neural_wordnet_relation_v68.py')


def _lexical_source():
    code=ARCH.read_bytes()
    tree=ast.parse(code)
    const={'WORD_VOCAB','CHAR_VOCAB','MAX_WORDS','MAX_GRAMS','_TOKEN'}
    funcs={'words','_hash','_grams'}
    safe=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            if (name:=node.targets[0].id) in const:
                safe.append(node);const.remove(name)
        elif isinstance(node,ast.FunctionDef) and node.name in funcs:
            safe.append(node);funcs.remove(node.name)
    assert not const and not funcs
    env={'re':re,'zlib':zlib}
    exec(compile(ast.Module(body=safe,type_ignores=[]),'v68_pure_lexical_encoding','exec'),env)
    return env,sha256(code).hexdigest()


def _norm_bag(ids):
    counts=Counter(ids)
    divisor=0
    for n in counts.values():divisor=gcd(divisor,n)
    return tuple((i,n//divisor) for i,n in sorted(counts.items())) if divisor else ()


def _words(rows):
    return {r[key] for r in rows for key in ('left','right')}


def _pair_conflicts(rows,features):
    groups=defaultdict(Counter)
    for r in rows:
        pair=tuple(sorted((features[r['left']],features[r['right']])))
        groups[pair][r['label']]+=1
    conflicts=[v for v in groups.values() if len(v)>1]
    return {'input_signatures':len(groups),'mixed_label_signatures':len(conflicts),
            'mixed_label_source_rows':sum(sum(c.values()) for c in conflicts),
            'forced_errors_for_any_deterministic_classifier_on_this_sample':sum(min(c.values()) for c in conflicts),
            'largest_mixed_bucket':max((sum(c.values()) for c in conflicts),default=0)}


def _word_buckets(vocab,hash_word):
    occupancy=Counter(hash_word(w) for w in vocab)
    hist=Counter(occupancy.values())
    return {'unique_lemmas':len(vocab),'occupied_nonzero_ids':len(occupancy),
            'unfilled_nonzero_ids':2047-len(occupancy),'multiword_id_buckets':sum(x>1 for x in occupancy.values()),
            'words_in_multiword_buckets':sum(x for x in occupancy.values() if x>1),
            'excess_words_beyond_one_per_occupied_id':len(vocab)-len(occupancy),
            'max_words_in_one_id':max(occupancy.values()),'bucket_occupancy_histogram':dict(sorted(hist.items()))}


def _sha(values):
    return sha256(json.dumps(values,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _math_oov(rows,lex,trained,native,occupied,word_id):
    result={}
    for name,field in (('body_referents','body_referent'),('question_referents','question_referent')):
        phrases=[str(r['provenance'][field]) for r in rows]
        tokens=[t for text in phrases for t in lex(text)]
        vocab=set(tokens); missing=vocab-trained
        result[name]={
            'phrase_rows':len(phrases),'unique_phrases':len(set(phrases)),
            'unique_words':len(vocab),'known_sampled_TRAIN_unique_words':len(vocab&trained),
            'OOV_unique_words':len(missing),'OOV_unique_words_present_in_official_index':len(missing&native),
            'OOV_unique_words_absent_from_eligible_wordnet_index':len(missing-native),
            'OOV_unique_words_hash_to_occupied_TRAIN_word_id_without_mask':sum(word_id(t) in occupied for t in missing),
            'known_token_occurrences':sum(t in trained for t in tokens),'token_occurrences':len(tokens),
            'all_tokens_known_phrase_rows':sum(set(lex(x))<=trained for x in phrases),
            'no_tokens_known_phrase_rows':sum(not (set(lex(x))&trained) for x in phrases),
        }
    return result


def audit(source=wordnet.SOURCE_PATH,seeds=(37,83)):
    begin=process_time()
    env,arch=_lexical_source()
    lex=env['words']; assert env['WORD_VOCAB']==2048
    word_id=lambda s:env['_hash'](s,env['WORD_VOCAB'])
    char=lambda s:_norm_bag(env['_grams'](s))
    groups={}
    for seed in seeds:
        train=wordnet.training_rows(seed=seed,source=source)
        dev=wordnet.development_rows(seed=seed,source=source)
        groups[seed]=(train,dev,_words(train),_words(dev))
    native=set(wordnet._index(str(Path(source).resolve()))[0])
    union=set().union(*(v for _,_,v,_ in groups.values()))
    aggregate={}
    union_pairs={}
    for seed,(train,dev,vocab,dwords) in groups.items():
        assert not vocab&dwords
        assert all(lex(w)==(w,) for w in vocab|dwords)
        ids={w:word_id(w) for w in vocab}
        occupied=set(ids.values())
        wfeat={w:(ids[w],char(w)) for w in vocab}
        char_only={w:char(w) for w in dwords}
        for r in train:
            pair=tuple(sorted((r['left'],r['right'])))
            if pair in union_pairs:
                assert union_pairs[pair]['label']==r['label']
            union_pairs[pair]=r
        aggregate[str(seed)]={
            'train_word_buckets':_word_buckets(vocab,word_id),
            'train_word_only_pair_conflicts':_pair_conflicts(train,ids),
            'train_word_and_mean_char_pair_conflicts':_pair_conflicts(train,wfeat),
            'dev':{'rows':len(dev),'official_dev_words':len(dwords),'exact_TRAIN_OOV_words':len(dwords-vocab),
                   'OOV_words_hash_to_occupied_TRAIN_word_id_without_mask':sum(word_id(w) in occupied for w in dwords),
                   'all_word_ids_masked_to_zero_conflicts':_pair_conflicts(dev,{w:0 for w in dwords}),
                   'char_only_mean_signature_pair_conflicts':_pair_conflicts(dev,char_only)},
            'original_math_train_names':{'V61':_math_oov(original_math.training_rows(seed),lex,vocab,native,occupied,word_id),
                                         'V64':_math_oov(renamed_math.training_rows(seed),lex,vocab,native,occupied,word_id)},
            'official_train_vocabulary_sha256':_sha(sorted(vocab)),
        }
    return {
      'source_sha256':wordnet.SOURCE_SHA256,'architecture_source_sha256':arch,'seeds':list(seeds),
      'results':aggregate,
      'union_train':{'word_buckets':_word_buckets(union,word_id),'unique_lexical_pairs':len(union_pairs),
                     'word_only_pair_conflicts':_pair_conflicts(list(union_pairs.values()),{w:word_id(w) for w in union}),
                     'word_and_mean_char_pair_conflicts':_pair_conflicts(list(union_pairs.values()),
                                                    {w:(word_id(w),char(w)) for w in union})},
      'limits':['Word-only exact indistinguishability uses unordered word-ID pairs because the model head is symmetric.',
                'Character feature signature models mean pooling by proportional hashed ngram counts, no weights. '
                'Removing exact signature collisions is not evidence learned features are actually distinct.',
                'Original math names are only V61/V64 generated TRAIN referents and query aliases, never held fixtures.',
                'Out of vocabulary means absent from sampled WordNet TRAIN words, not absence of a nonzero hash or concept.',
                'Official dev is the local word-disjoint V68 source partition, not a claim about independent model performance.'],
      'cpu_seconds':process_time()-begin,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=wordnet.SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.source),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
