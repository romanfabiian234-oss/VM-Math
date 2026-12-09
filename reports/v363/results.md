# Exact probability corrections and an omitted outcome (V363)

Source: Bertsekas and Tsitsiklis, [author errata for Introduction to Probability, 2nd ed.](https://web.mit.edu/dimitrib/www/prob-errata_2ndedition.pdf), verified PDF SHA-256 `b93fb22d49650ab5a43126946cf676a3df5e236f9667f92a45af9edb04b94b09`. Mathematical assertions were checked independently; no source pages or outside code were included.

- **Boundary states (p. 63).** The restored one-step equation is for interior states, not absorbing endpoints. Exact rational elimination matched the first-difference solution on all 40 tested size/probability combinations, including fair and degenerate transition probabilities. The endpoint success probabilities are 0 and 1 by definition. These 40 parameter settings are not independent problem roots.
- **Moments (p. 192).** A product of independent symmetric signs has variance 1. Subtracting the product of the *second moments* instead of the squared product of the means would yield 0. The distinction follows directly from the definition of variance.
- **Finite versus infinite event (p. 281).** For three independent uniform variables, the chance their minimum is at least 1/3 is 8/27. For an infinite sequence it is zero: the event is the decreasing intersection of the finite events, with probabilities tending to zero. This verifies the corrected inequality can be strict.
- **Threshold error event (p. 427).** The displayed event includes X=0 in the lower tail. The errata's displayed finite sum starts that tail at 1, losing prior mass × (1−p₂)ⁿ. With four tosses, equal priors, p₁=1/4, p₂=3/4 and threshold 2, enumerating all outcome sequences gives 5/32, whereas the displayed sum gives 79/512, short by 1/512. This is an explicit diagnostic under the stated binomial event, not a replication of the book's numerical example.

Four distinct diagnostic families from one publication. No new weights, fit, or model-quality claim.
