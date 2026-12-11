"""V365: aggregate-only paired source admission; no model training."""
from pathlib import Path
import collections as C, hashlib as H, json, re, unicodedata as U, time
from decimal import Decimal,InvalidOperation

def norm(s):
    return " ".join(U.normalize("NFKC",s).casefold().split())
def digest(s):
    return H.sha256(s.encode()).hexdigest()
def val(s):
    s=s.strip().replace(",","").replace("$","").replace("%","")
    try:
        d=Decimal(s)
        if d.is_finite(): return d
    except InvalidOperation: pass
    return None
def numbers(s):
    return tuple(sorted(Decimal(x.replace(",","")) for x in re.findall(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)",norm(s))))
def words(s):
    return C.Counter(re.findall(r"[a-z]+",norm(s)))
def rows(p,expect):
    assert H.sha256(Path(p).read_bytes()).hexdigest()==expect
    return [json.loads(l) for l in Path(p).read_text().splitlines()]

begin=time.monotonic()
full=rows("gsmplus-full.jsonl","885c279bfa9cde767ea23f79fd462d566fa0dbf6af9f2dcf30c75aa94f3d4041")
mini=rows("gsmplus-mini.jsonl","6653b4b941956da12ba0af2eae660800db13a901123553b163b77be2d20eb7d5")
mini_keys={norm(x["seed_question"]) for x in mini}
full_keys={norm(x["seed_question"]) for x in full}
assert mini_keys<=full_keys
outside=[x for x in full if norm(x["seed_question"]) not in mini_keys]
assert not ({norm(x["seed_question"]) for x in outside}&mini_keys)
sc=C.defaultdict(lambda:{"rows":0,"roots":set(),"matches":C.Counter(),"same_lexemes":C.Counter(),"duplicates":0})
qualified=C.defaultdict(set)
seen=set()
for x in outside:
    a,b=map(norm,[x["seed_question"],x["question"]]);v1,v2=map(val,[x["seed_answer"],x["answer"]])
    typ=x["perturbation_type"];t=sc[typ];t["rows"]+=1;t["roots"].add(a)
    k=(a,b)
    if k in seen:
        t["duplicates"]+=1;continue
    seen.add(k)
    if a==b or v1 is None or v2 is None: continue
    na,nb=map(numbers,[a,b])
    if not na or na!=nb: continue
    label="same_answer" if v1==v2 else "changed_answer"
    t["matches"][label]+=1
    if words(a)==words(b): t["same_lexemes"][label]+=1
    qualified[label].add(a)
def safe(t): return {k:(len(v) if isinstance(v,set) else dict(v) if isinstance(v,C.Counter) else v) for k,v in t.items()}
obj=dict(full_rows=len(full),mini_rows=len(mini),full_roots=len(full_keys),mini_roots=len(mini_keys),outside_rows=len(outside),outside_roots=len(full_keys-mini_keys),same_answer_roots=len(qualified["same_answer"]),changed_answer_roots=len(qualified["changed_answer"]),roots_with_both=len(qualified["same_answer"]&qualified["changed_answer"]),strata={k:safe(v) for k,v in sorted(sc.items())},elapsed_seconds=round(time.monotonic()-begin,4))
Path("v365-admission.json.tmp").write_text(json.dumps(obj,indent=2)+"\n");Path("v365-admission.json.tmp").replace("v365-admission.json");print(json.dumps(obj))
