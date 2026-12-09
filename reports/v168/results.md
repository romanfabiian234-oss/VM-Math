# V168–V169 · frozen diagnosis of refusal versus ranking

Same 240 V166 cases, no new fit, no further tuning. Oracle methods are
diagnostic upper bounds, not valid ordinary inference.

| Arm | Native pointer / 240 | With true unique/nonunique label / 240 | Fixed positive-logit count / 240 | Forced rank on 120 known-unique / 120 |
| --- | ---: | ---: | ---: | ---: |
| Answer-only 37 | 204 | 204 | 204 | 84 |
| Answer-only 83 | 168 | 228 | 168 | 108 |
| Provenance 37 | 132 | 204 | 132 | 84 |
| Provenance 83 | 144 | 216 | 192 | 96 |

True uniqueness removes 72 errors for each provenance model, but ranking
still misses 36 and 24 answerable cases. Therefore improving abstention
alone is insufficient. The fixed logit policy added 48 correct pointers in
one seed only, and this was a diagnostic reused panel, not a promotion.
Next isolate missing versus conflicting evidence with a dedicated
count-matched uniqueness control and an evidence-conditioned ranking
head. Use new data, ideally source-backed current/archived pairs, not
another shallow threshold sweep on this panel.

Actual ready→start 0.106s; eval→diagnostic 0.014s. The previous series
finished 22.68s before this series started, including hypothesis drafting.
No Work/Codex or paid compute.
