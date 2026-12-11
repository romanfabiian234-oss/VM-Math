"""Author benchmark admission and leakage-resistant baselines for scope preferences."""
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
from experiment_queue import atomic

FILES={
 'datasets-exp1b_base_dataset.csv':'961313e21a3804d23532fe4fbf3aff712b62277f0b62b470cc2c8ccc0f4a8bb0',
 'human_results-exp1b_human_results_cleaned.csv':'7cc596319c16b64757c1673674f68189a89b01ea54298b8dd64d1ea16409e6f7',
 'LICENSE':'e69268828e67ffd1d3393a2d3530f97df6deaa0b961039fc971abea28cec8715',
}
FIELDS=('sentence','OP1','OP2','OP1_type','OP2_type','gold_scope_label')


def load(path):
    for name,h in FILES.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=h:
            raise ValueError('unexpected source bytes: '+name)
    with (path/next(iter(FILES))).open(newline='') as f:
        source=list(csv.DictReader(f))
    with (path/list(FILES)[1]).open(newline='') as f:
        human=list(csv.DictReader(f))
    pairs=defaultdict(list)
    for x in source:
        pairs[x['idx']].append(x)
    assert len(pairs)==len({x['sentence'] for x in source})
    canonical={}
    for k,(x,y) in pairs.items():
        assert all(x[j]==y[j] for j in FIELDS)
        assert {x['gold_ans'],y['gold_ans']}=={'A','B'}
        assert x['Option A']==y['Option B'] and x['Option B']==y['Option A']
        canonical[k]=x
    votes=defaultdict(Counter)
    participant_choices=defaultdict(list)
    label_drift=Counter()
    drift_stimuli=set()
    for x in human:
        y=canonical[x['idx']]
        assert all(x[k]==y[k] for k in FIELDS[:-1])
        assert (x['Option A'],x['Option B']) in ((y['Option A'],y['Option B']),(y['Option B'],y['Option A']))
        assert x['gold_ans'] in 'AB' and x['response'] in 'AB'
        effective=(x['idx'],x['workerid'])
        gold_final=y['Option '+y['gold_ans']]
        gold_human=x['Option '+x['gold_ans']]
        assert (gold_final==gold_human)==(x['gold_scope_label']==y['gold_scope_label'])
        if gold_final!=gold_human:
            label_drift['human_rows_with_flipped_metadata']+=1
            drift_stimuli.add(x['idx'])
        pref=y['gold_scope_label'] if x['Option '+x['response']]==gold_final else nxt(y['gold_scope_label'])
        participant_choices[effective].append(pref)
    repeat=Counter()
    vote_sensitivity=defaultdict(Counter)
    for (key,_),choices in participant_choices.items():
        vote_sensitivity[key].update(choices)
        if len(set(choices))!=1:
            repeat['conflicted_pairs_dropped']+=1
            repeat['conflicting_response_rows']+=len(choices)
            continue
        votes[key][choices[0]]+=1
        repeat['identical_duplicate_rows_removed']+=len(choices)-1
    assert set(votes)==set(vote_sensitivity)==set(canonical)
    for key in canonical:
        counts=[votes[key],vote_sensitivity[key]]
        if len({(c['surface']>c['inverse'])-(c['inverse']>c['surface']) for c in counts})>1:
            repeat['majority_status_changed']+=1
    label_drift['affected_stimuli']=len(drift_stimuli)
    return canonical,votes,len(source),repeat,label_drift,drift_stimuli

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows,votes,raw,repeat,drift,drift_stimuli=load(a.source)
    def lex(r):
        return tuple(sorted((r['OP1'].casefold(),r['OP2'].casefold())))
    def typepair(r):
        return r['OP1_type'],r['OP2_type']
    groups=defaultdict(set)
    for k,r in rows.items():
        groups[lex(r)].add(k)
    totals=Counter()
    scores=defaultdict(Counter)
    for group,held in sorted(groups.items()):
        train=set(rows)-held
        assert all(lex(rows[k])!=group for k in train)
        global_n=Counter(rows[k]['gold_scope_label'] for k in train)
        conditional=defaultdict(Counter)
        for k in train:
            r=rows[k];conditional[typepair(r)][r['gold_scope_label']]+=1
        for k in held:
            r=rows[k];target=r['gold_scope_label'];h=votes[k];n=h.total()
            agree=Fraction(h[target],n);totals['human_choices']+=n
            totals['choice_agrees_with_gold']+=h[target]
            totals['strict_majority_matches_gold']+=agree>Fraction(1,2)
            if k in drift_stimuli:
                drift['strict_majority_matches_final']+=agree>Fraction(1,2)
                drift['ties']+=agree==Fraction(1,2)
                drift['votes_match_final']+=h[target]
                drift['clean_votes']+=n
            totals['ties']+=agree==Fraction(1,2)
            totals['strict_majority_disagrees_gold']+=agree<Fraction(1,2)
            totals['at_least_one_dissent']+=agree<1
            candidates=conditional[typepair(r)]
            d=global_n['surface']>=global_n['inverse']
            prob=Fraction(candidates['surface']+2, candidates.total()+4)
            predictions={'always_surface':True,'train_global_majority':d,
                         'type_pair_smoothed':prob>=Fraction(1,2),
                         'type_pair_confidence_gate':None if Fraction(1,4)<prob<Fraction(3,4) else prob>=Fraction(1,2)}
            for label,s in predictions.items():
                c=scores[label]
                c['n']+=1
                if s is None:
                    c['abstained']+=1;continue
                pref='surface' if s else 'inverse'
                c['covered']+=1
                c['correct_gold']+=pref==target
                c['held_votes']+=n
                c['agrees_with_held_human_choices']+=h[pref]
                if h['surface']!=h['inverse']:
                    c['non_tied_majorities']+=1
                    c['matches_non_tied_majority']+=h[pref]>h[nxt(pref)]
    atomic(a.out,dict(route='scope_preference_grouped_gate',raw_presentation_rows=raw,unique_sentences=len(rows),
                      unordered_lexical_groups=len(groups),voting=totals,participant_dedup=repeat,metadata_drift=drift,modelled_policy=scores,
                      target='Authors’ gold/participant choice is a preference, not truth. Vote rows used in dataset validation are not an independent replication. No identities or sentence text exported.'))
def nxt(x):
    return 'surface' if x=='inverse' else 'inverse'
if __name__=='__main__':
    main()
