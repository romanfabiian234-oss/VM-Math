# Inverse arithmetic: is there a solution?

An integer produced by an inverse formula need not satisfy the original question. The opt-in module checks two relations **after** a caller has provided the intended roles. It does not parse questions, train a classifier, change a default, or replace the existing [typed quotient](../typed-ratio-stages-r2/).

## Run

Python 3.10+, standard library. Keep the sibling typed-ratio-stages-r2 directory intact.

```sh
PYTHONPATH=../typed-ratio-stages-r2 python3 -B -m unittest -v test_d12xar_inverse_premises
PYTHONPATH=../typed-ratio-stages-r2 python3 -B -c 'import test_d12xar_inverse_premises as T; print(T.grids())'
```

```python
from d12xar_inverse_premises import partner, divisor

# Both yield 6 under the product shortcut, but only one satisfies both facts.
assert partner(known=10, common=2, multiple=30).unique_value == 6
assert partner(known=6, common=2, multiple=18).status == 'impossible'

# Both yield 4 from the rearranged equation. A remainder of 4 is too big.
assert divisor(dividend=19, quotient=4, remainder=3).unique_value == 4
assert divisor(dividend=20, quotient=4, remainder=4).status == 'impossible'
assert divisor(dividend=7, quotient=0, remainder=7).witnesses == (8, 9)
```

The keyword-only functions require built-in integers. Invalid types raise ValueError. A mathematically incompatible integer tuple produces `impossible` with an empty witness tuple, not a numeric answer. `unique` provides the only value and its singleton witness. `nonunique` gives two distinct verified witnesses, **not** a recommendation to pick the smaller one.

### Missing positive partner

Given a known positive integer a, a claimed GCD g and a claimed LCM m, find positive b. The identity ab=gm fixes the only possible candidate. Necessarily g divides a and a divides m. Write a=gu, m=av, so b=gv. Then gcd(a,b)=g gcd(u,v). Thus those two divisibilities plus gcd(u,v)=1 are necessary and sufficient; the LCM then also equals m. The implementation additionally checks both forward identities. Nonpositive supplied values lie outside this positive-integer relation. In particular, an impossible status here need not apply to definitions that extend GCD/LCM to zero inputs.

### Missing positive divisor

For dividend n, quotient q, remainder r, require n=qd+r and 0≤r<d. This is Euclidean division with positive d, also for negative n, not rounding toward zero. If q≠0, (n−r)/q must be an exact integer strictly larger than r. The fixed typed ratio helper handles integrality; the relation adds the inequality and checks the original divmod. If q=0 and n=r≥0, **every** integer greater than r is a solution. Otherwise q=0 gives no solution. A zero quotient is not a license to divide by zero or to call every case impossible.

## Verification

Exhaustive synthetic checks compare with forward enumeration. For a,g,m from 1 to 30 any admissible b divides m, so searching through m is complete. Of 27,000 tuples, 240 have a partner. An integer shortcut result occurs on 6,230 impossible tuples, including 36 that also satisfy both simple divisibilities. For n from −28 to 28, q from −8 to 8 and r from −1 to 8, a positive solution with q≠0 is at most |n−r|. With q=0 the grid includes the two smallest witnesses when solutions exist. Of 9,690 tuples there are 839 unique, 9 nonunique and 8,842 impossible; 630 impossible tuples nevertheless have a positive integer value from the shortcut. These counts depend on the test grid, not a frequency estimate for word problems.

## Why this was tested: weak-label admission

An official MathQA **TRAIN** audit motivated the check. These diagnostics are not a benchmark or proof of language understanding; the commands above regenerate only the public mathematical tests, not the corpus run. The numerical option, rationale and source derivations were never predictor features. No model was fitted. The official test split was not used.

* Before inspecting candidate formulas, build lexical components across 29,837 MathQA and 7,473 GSM8K TRAIN prompts. Link exact digit-masked tokens and 4-gram Jaccard ≥0.68 in either masked text or a vocabulary view replacing infrequent words (fewer than 9 primary TRAIN documents). Exclude components touching the comparison corpus or a deterministic one-seventh reserve. Strict three-distinct-literal admission left 2,352 rows.
* Require two binary operations, each physical number exactly once, one intermediate reference, matching **ordered** literal annotation, exact integer stages, and the exact selected plain-number option without duplicated identical text. Of 111 matches, one per lexical component leaves **40 groups across 11 permutation families**, below the declared minimum 60 groups. All 143 ordered-tree mismatches in this *short* screen were commutations of addition or multiplication, **not** evidence of mathematical errors. The prespecified rejection was not changed. One pair of distinct lexical groups still shared identical ordered numbers and a function. Lexical grouping is not proof of independent meanings.
* A separate necessary-support bound on longer connected trees with 3–6 physical slots, >2 steps and a direct pair of single-occurrence leaves gave 194 lexical groups before the exact checks. At most 42 remained after the prior-group, integer-step, literal-tree and selected-option screens, below the separate 180-group requirement. This branch also stopped without training.
* Two model reviewers separately interpreted the first 24 surviving groups in the precommitted text-only order, before seeing each other's answers or source formulas. Both were clear on 12, both conditional on 10, differed on clarity on one, and rejected one inconsistent GCD/LCM problem despite its integer option match. They agreed on the 23 non-null plans. On those, 23 answers and rational expressions but only 22 signed partial integer functions matched the source. The separate mismatch is an intermediate-integrality distinction: for example (12×3)/4 is 9 whereas 12/(4/3) is undefined over exact integers. Conditional readings are not treated as unconditional ground truth. The review was purpose-selected, not a prevalence estimate.

The linked source [MathQA](https://aclanthology.org/N19-1245/) is used for research diagnostics only. The public package contains no raw questions, sample identifiers, source answers, individual review judgments or predictor weights.
