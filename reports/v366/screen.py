import json,re,hashlib,collections as c, unicodedata as u
from pathlib import Path
from decimal import Decimal
def rows(f,h):
 b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h;return [json.loads(x) for x in b.splitlines()]
def n(s):return " ".join(u.normalize("NFKC",s).casefold().split())
def v(s):
 if not isinstance(s,str):return None
 s=s.rsplit("####",1)[-1].strip().replace(",","").strip("$%")
 try:
  d=Decimal(s);return d if d.is_finite() else None
 except ArithmeticError:return None
S=rows('SEM.jsonl','703a07020f6cef485edf6213c4ee985c11dc1386fc234e3cdb035ddab97061d2')
P=rows('PlusSEM.jsonl','3a4356e8f180e4b139f7ce96b88163eae2850aa2a9da67172afbce7483b91283')
M=rows('gsmplus-mini.jsonl','6653b4b941956da12ba0af2eae660800db13a901123553b163b77be2d20eb7d5')
m={n(x['seed_question']) for x in M}
index=c.defaultdict(list)
for x in S:index[(x['original_id'],n(x['gsm8k_question']))].append(x)
admitted=set(); b=c.Counter()
for x in P:
 root=n(x['gsm8k_question']); key=(x['original_id'],root)
 if root in m:b['mini_overlap']+=1;continue
 if x['gsmplus_perturbation_type']!='problem understanding':continue
 b['paraphrase_rows_outside_mini']+=1
 sig,para=v(x['gsm8k_final_answer']),v(x['gsmplus_answer'])
 if sig is None or sig!=para or n(x['gsmplus_question'])==root:continue
 b['label_checked_paraphrases']+=1
 ordered={(n(s['question']),v(s['final_answer'])) for s in index[key] if v(s['gsm8k_final_answer'])==sig and v(s['final_answer']) is not None and v(s['final_answer'])!=sig and n(s['question']) not in {root,n(x['gsmplus_question'])}}
 if not ordered:continue
 admitted.add(key)
 b['distinct_sem_candidates_for_paraphrase_rows']+=len(ordered)
out={'sem_rows':len(S),'plussem_rows':len(P),'counts':dict(b),'candidate_distinct_roots':len(admitted),'status':'author-label candidate screen; needs independent semantic and equation checks'}
tmp=Path('v366-admission.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace('v366-admission.json');print(json.dumps(out))
