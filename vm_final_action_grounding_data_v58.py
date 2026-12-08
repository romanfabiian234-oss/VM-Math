"""Numeral-local text evidence over frozen V55 TRAIN disjoint429.

Punctuation spans are an input feature/diagnostic, not semantic role gold.
Original questions and all final-action targets remain unchanged.
"""
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

import vm_authentic_final_step_v55 as base
from vm_gsm8k_two_step_plan_data import TOKEN

SOURCE_PATH=base.SOURCE_PATH
DISJOINT_TARGET_SHA256='e5143e987ddf876242cdf517d0d657d39d8145ec8711706040781fa7b3fe5639'
CLAUSE_RADIUS=12
MAX_CLAUSE_TOKENS=2*CLAUSE_RADIUS+1
MODEL_TOKEN_SOURCE=Path(__file__).with_name('neural_transfer_story.py')
MODEL_LOCAL_SOURCE=Path(__file__).with_name('neural_final_action_local_v58.py')
DIGITS=re.compile(r'[0-9]+')
PUNCT_HARD=frozenset(('.', '!', '?'))
PUNCT_CLAUSE=frozenset((',', ';', ':'))


def _json(objects):
    return json.dumps(objects,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()


def _token_pin():
    blob=MODEL_TOKEN_SOURCE.read_bytes()
    for node in ast.parse(blob).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TOKEN' for t in node.targets):
            assert isinstance(node.value,ast.Call) and isinstance(node.value.args[0],ast.Constant)
            assert node.value.args[0].value==TOKEN.pattern
            return sha256(blob).hexdigest(),sha256(_json([TOKEN.pattern,TOKEN.flags])).hexdigest()
    raise ValueError('shared tokenizer definition shifted')


def _sentences(tokens):
    sentences=[]; start=0
    for i,t in enumerate(tokens):
        if t not in PUNCT_HARD: continue
        sentences.append((start,i+1,'question' if t=='?' else 'statement'))
        start=i+1
    if start<len(tokens):
        sentences.append((start,len(tokens),'unknown'))
    return sentences


def _lexical(tokens):
    return [t for t in tokens if any(c.isalpha() for c in t)]


def numeral_clause_map(text):
    """All physical decimals, with bounded half-open token and original char spans."""
    if not isinstance(text,str) or not text:
        raise ValueError('raw question text required')
    matches=list(TOKEN.finditer(text.lower()))
    if not matches or len(matches)>192:
        raise ValueError('raw token width outside model limit')
    tokens=[m.group() for m in matches]
    sent_by_token={}
    for sentence in _sentences(tokens):
        s,e,_=sentence
        sent_by_token.update((i,sentence) for i in range(s,e))
    actual=[]
    for k,t in enumerate(tokens):
        if DIGITS.fullmatch(t) is None:
            continue
        assert text[matches[k].start():matches[k].end()]==t
        sentence_start,sentence_end,kind=sent_by_token[k]
        lo=max((i+1 for i in range(sentence_start,k) if tokens[i] in PUNCT_CLAUSE),default=sentence_start)
        hi=min((i for i in range(k+1,sentence_end) if tokens[i] in PUNCT_CLAUSE),default=sentence_end)
        fallback=not _lexical(tokens[lo:hi])
        if fallback:
            lo,hi=sentence_start,sentence_end
        start=max(lo,k-CLAUSE_RADIUS);end=min(hi,k+CLAUSE_RADIUS+1)
        assert 0<=start<=k<end<=len(tokens) and end-start<=MAX_CLAUSE_TOKENS
        lexical=_lexical(tokens[start:end])
        span={'numeral_token_index':k,'numeral_char_start':matches[k].start(),
              'numeral_char_end':matches[k].end(),'token_start':start,'token_end':end,
              'char_start':matches[start].start(),'char_end':matches[end-1].end(),
              'sentence_token_start':sentence_start,'sentence_token_end':sentence_end,
              'segment_kind':kind,'fallback_to_sentence':fallback,
              'truncated_for_radius':start!=lo or end!=hi,'lexical_token_count':len(lexical),
              'clause_numeric_count':sum(bool(DIGITS.fullmatch(x)) for x in tokens[start:end])}
        assert span['char_start']<=span['numeral_char_start']<span['numeral_char_end']<=span['char_end']
        actual.append(span)
    if not 1<=len(actual)<=16:
        raise ValueError('physical numeral inventory outside model limit')
    return actual


def training_rows(source_path=SOURCE_PATH):
    """Frozen disjoint429 original TRAIN receipts with additional evidence spans."""
    _token_pin()
    rows=base.training_rows(source_path=source_path,limit=127,exclude_existing_train_anchors=True)
    ref=[(r['id'],r['operand_pointer'],r['operator'],r['accumulator_side'],r['predecessor_annotation_index'])
         for r in rows]
    if len(rows)!=429 or sha256(_json(ref)).hexdigest()!=DISJOINT_TARGET_SHA256:
        raise ValueError('frozen V55 disjoint429 target receipt changed')
    out=[]
    for row in rows:
        spans=numeral_clause_map(row['text'])
        assert [s['numeral_token_index'] for s in spans]==row['numeric_token_indices']
        assert [[s['numeral_char_start'],s['numeral_char_end']] for s in spans]==row['numeric_char_spans']
        assert 0<=row['operand_pointer']<len(spans)
        out.append(dict(row,numeral_clauses=spans))
    return out


def _signature(tokens,start,end):
    return tuple(_lexical(tokens[start:end]))


def audit_source(source_path=SOURCE_PATH):
    t=process_time()
    rows=training_rows(source_path)
    source_sha,token_sha=_token_pin()
    cand=Counter(); final=Counter(); receipt_roles=Counter()
    actual_local=Counter(); actual_local_target=Counter()
    model_code=MODEL_LOCAL_SOURCE.read_bytes()
    radius=next(ast.literal_eval(a.value) for a in ast.parse(model_code).body
                if isinstance(a,ast.Assign) and any(isinstance(k,ast.Name) and k.id=='LOCAL_RADIUS'
                   for k in a.targets))
    assert type(radius) is int and 0<=radius<=12
    for r in rows:
        tokens=TOKEN.findall(r['text'].lower())
        spans=r['numeral_clauses']
        signatures=[_signature(tokens,x['token_start'],x['token_end']) for x in spans]
        bags=[tuple(sorted(s)) for s in signatures]
        bounds=[(s['token_start'],s['token_end']) for s in spans]
        model_scope=[]
        for x in spans:
            j=x['numeral_token_index']
            s0=max(x['sentence_token_start'],j-radius); s1=min(x['sentence_token_end'],j+radius+1)
            # The current V58 lexical mask includes punctuation but excludes decimals.
            model_scope.append(tuple(sorted(t for t in tokens[s0:s1] if not DIGITS.fullmatch(t))))
        for k,x in enumerate(spans):
            target=k==r['operand_pointer']
            for c in (cand,final) if target else (cand,):
                c['candidates']+=1
                c[x['segment_kind']]+=1
                c['fallback_to_sentence']+=x['fallback_to_sentence']
                c['truncated_for_radius']+=x['truncated_for_radius']
                c['no_lexical_tokens']+=not signatures[k]
                c['same_physical_span_other_candidate']+=bounds.count(bounds[k])>1
                c['same_ordered_lexical_signature_other_candidate']+=signatures.count(signatures[k])>1
                c['same_bag_lexical_signature_other_candidate']+=bags.count(bags[k])>1
                c['multiple_digits_in_local_span']+=x['clause_numeric_count']>1
            for c in (actual_local,actual_local_target) if target else (actual_local,):
                c['candidates']+=1
                c['no_nonnumeric_tokens']+=not model_scope[k]
                c['no_alphabetic_tokens']+=not _lexical(model_scope[k])
                c['same_nonnumeric_token_bag_other_candidate']+=model_scope.count(model_scope[k])>1
            if target:
                receipt_roles[(r['operator'],x['segment_kind'])]+=1
    receipt=[(r['id'],r['numeral_clauses']) for r in rows]
    return {'source_sha256':base.source.SOURCE_SHA256,'source_commit':base.source.SOURCE_COMMIT,'split':'TRAIN only',
            'tokenizer_module_sha256':source_sha,'token_regex_sha256':token_sha,'clause_radius':CLAUSE_RADIUS,
            'maximum_clause_tokens':MAX_CLAUSE_TOKENS,'rows':len(rows),'candidates':dict(cand),
            'target_candidates':dict(final),
            'target_op_by_segment':{f'{op}:{kind}':n for (op,kind),n in receipt_roles.items()},
            'span_coordinate_sha256':sha256(_json(receipt)).hexdigest(),
            'unchanged_v55_target_sha256':DISJOINT_TARGET_SHA256,
            'current_model_local_window_diagnostic':{'model_source_sha256':sha256(model_code).hexdigest(),
                  'radius':radius,'predicate':'same punctuation sentence, within radius, omit numeric tokens; includes punctuation',
                  'all_candidates':dict(actual_local),'targets':dict(actual_local_target)},
            'limits':['Question labels mean only the punctuation-delimited sentence ends in a question mark.',
                      'Semicolon/colon/comma slicing and bounded sentence fallback are not syntactic parses.',
                      'Lexical ambiguities are exact equality of nonnumeric local words (order or bag), not all semantic ambiguities.',
                      'Original final role labels remain the frozen structural annotations; no semantic labels inferred from clause segmentation.',
                      'No held, TEST, external publication, model, or training.'],
            'cpu_seconds':process_time()-t}
