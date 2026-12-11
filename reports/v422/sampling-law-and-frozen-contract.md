# V665–V666: Sampling law and answer shape

## V665: Same counts and uniform marginals do not fix the probability

For two distinct labeled items where each draw position is marginally uniform, let N be the inventory size, M the largest class size, and S the number of singleton classes. The sharp same-class probability interval is

- lower = max(0, 2M−N)/N;
- upper = 1−S/N if S≠1, and 1−2/N if S=1.

For the lower bound, the probability both draws lie in the largest class is at least 2M/N−1 by inclusion–exclusion. For attainment, arrange class members consecutively on a cycle and draw the second item a fixed floor(N/2) positions after the first. Every class of size at most N/2 has zero overlap with its shifted copy; a larger block contributes 2M−N matches. For the upper bound, a singleton on the first draw always causes a mismatch; if there is only one singleton, the disjoint event of that singleton on the second draw adds another 1/N. Attain by cycling within each nonsingleton class and placing all singletons in their own cycle when there are at least two. For one singleton, insert it into any nonsingleton cycle. Convex mixtures attain the whole interval.

Of 682 integer partitions with 2–15 items, 641 gave a nontrivial interval. For 137 partitions of size ≤10, an independent exact assignment oracle confirmed both optima; the other 545 used explicit witness checks. The assignment reduction is valid because any doubly stochastic zero-diagonal coupling is a convex combination of fixed-point-free permutation matrices. With two items of each class, identical marginals permit any probability from 0 to 1. Uniform ordered draws without replacement yield 1/3, and independent uniform draws with replacement yield 1/2. These are distinct contracts, not inconsistent calculations. For the standard distinction between equal marginals and joint probabilities, see [Lohr, Probability Concepts Used](https://www.stat.cmu.edu/~brian/303-2011/week03/articles/lohr-appendix-b.pdf#page=3).

## V666: Frozen text gate does not transfer better than the baseline

On 18 original, contrastive directives the evidence gate got 15/18 vs 2/18 for guarantee-keyword/default-uniform. On seven manually authored academic-source paraphrases, both achieved 4/7. The evidence gate made three abstentions on valid uniform-probability prompts phrased as well-shuffled or uniformly ordered, not explicit uniform subsets. The output router also confused one implicit minimum-probability-threshold prompt with a fixed-budget probability. This is a small, author-selected, mostly card-domain diagnostic, not a blind language benchmark; source paraphrases are not provided as training material.

Examples are grounded in the teaching sources from [Harvard](https://rafalab.dfci.harvard.edu/dsbook/probability.html), [Washington](https://courses.cs.washington.edu/courses/cse312/26su/lecture/04-probability.pdf#page=50), [Colby](https://personal.colby.edu/personal/e/erandles/papers/Course_Notes/MA381_Notes.pdf#page=39), [UMass](https://people.cs.umass.edu/~barring/cs291b/exams/test1sol.html), [MIT](https://ocw.mit.edu/courses/14-30-introduction-to-statistical-methods-in-economics-spring-2009/9c89201451ee315f78f75d1dcdfef47e_MIT14_30s09_lec03.pdf#page=2), [Colorado](https://home.cs.colorado.edu/~yuvo9296/courses/csci2824/sect29-probability1.html), and [Boston College](https://cs.bc.edu/~straubin/csci2244-2019/Lecture2.pdf#page=1). No route promoted and no fit performed. Test law inference on structurally different random mechanisms before considering a routing change.
