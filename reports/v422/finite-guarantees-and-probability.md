# V663–V664: Class counts are not guarantees

A solver given typed group membership and a goal must separate a count of classes, a minimum sample size that forces an event, and a probability at a fixed sample size. These experiments do not score a text parser or train a model.

## V663: Overlapping populations

For the event “some group i contributes at least r_i selected members”, avoiding the event imposes every cap r_i−1 simultaneously. Compress population into membership-pattern atoms. Dynamic programming retains the maximum selected count and an adverse witness for each reachable load vector. If the full population still avoids the event, return no feasible threshold rather than one more than the inventory. A zero goal succeeds at size zero. Monotonicity makes one plus the largest adverse subset size the minimum feasible guarantee whenever that size exists.

The result and adverse witness passed 1,200 independent labeled-subset fixtures, including 292 impossible thresholds and 437 immediate outcomes. In the three-group triangle of pairwise-overlapping singleton atoms, any two items force a shared group but one does not. The raw “naive_clamped” statistic compares against an intentionally invalid sum that also mishandles zero/impossibility; it is not a pure estimate of overlap effects or model accuracy.

## V664: Probability and disjoint pairs

Weight the count of q labeled items from a membership atom of size n by binomial(n,q), preserving the number of drawn items as part of the state. Divide adverse counts at fixed sample size by binomial(N,k) and subtract from one. Exact probabilities matched 2,540 independent labeled-subset checks. On 460 populations, the first probability-one sample size matched the worst-case packing result, including populations with no guarantee. This equivalence depends on the uniform law assigning positive probability to every feasible subset.

For r disjoint pairs across disjoint categories, the event is sum floor(x_i/2) ≥ r, not a single-category 2r-kernel. An adverse subset can take one from each nonempty category freely; upon funding a pair with its r−1 budget, the added capacity is two except for saturation at a positive even population, when the final increment is only one. Maximize by using two-item increments first. In 1,700 comparisons with full count-vector enumeration, all thresholds matched; 421 differed from requiring all pairs in one category.

## External cases (manually typed, no parser score)

- [MIT Mathematics for Computer Science, §12.3](https://people.csail.mit.edu/meyer/mcs-edit-6-17-10-reordered-chapters.pdf#page=379): three nonempty colors force a pair at four feasible draws; the test uses a minimal feasible inventory, not a claimed source inventory.
- [UT Austin M 302, quiz solutions for 2/4](https://web.ma.utexas.edu/users/mks/302sp05/solns.html): supplied typed contracts give thresholds 3, 5 and 12 for one pair, two disjoint pairs and a specified-color pair respectively.
- [Brian Harvey, Berkeley, Discrete Mathematics](https://people.eecs.berkeley.edu/~bh/v3ch2/math.html): computed exact probability 7/15 for the source's two-draw example; the computed worst-case threshold on the same inventory is three, a different output contract.

No VM-Math language routing or training was promoted. A useful next test is to freeze a verifier for the output contract, then test it on paraphrases that vary guarantee, sampling distribution, witness, and whether pairs share a category, keeping the underlying items and arithmetic fixed.
