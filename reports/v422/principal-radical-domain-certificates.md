# V670–V671: Squared equations retain sign and domain obligations

## V670: One principal square root, rational domain

For real x, the typed equality sqrt(L(x)^2 + P(x)/Q(x)) = L(x) is equivalent to P(x)=0, Q(x)≠0, L(x)≥0, and any additional exclusions inherited from the original expression. Under these clauses the radicand is automatically nonnegative. In particular, a canceled factor can remove a symbol from the simplified expression, not restore the excluded value in the original equation.

Across 1,950 constructed quadratics whose real candidate roots are known exactly, the reduced polynomial alone gave a different solution set in 1,515 cases. We checked 25,482 exact substitutions into the original radical on the two right-hand-side signs. Changing only the principal sign, while retaining the same squared polynomial, changed the accepted set in 1,748 fixtures from this deliberately adversarial panel; none of these frequencies estimates a general dataset error rate. A total of 737 of the original variants had empty guarded solution sets.

## V671: Two principal roots, two sign obligations

For A,B≥0 and s=±1, consider sqrt(A)+s sqrt(B)=c. Isolate sqrt(A)=c−s sqrt(B); require the latter nonnegative before squaring. With c≠0, the next equality is T = −2sc sqrt(B), where T=A−B−c². Require its sign to agree, allowing zero, before enforcing T²=4c²B. If c=0 use the difference (A=B) or sum (A=B=0) branch directly. These conditions give equivalence over the real numbers, not just necessity. Rational-point checking uses an independent integer-square oracle: when c is a nonzero rational and both radicands are rational, any true solution must make each root rational, by isolating either from the once-squared equality; zero difference is checked separately.

On 4,500 rational probes, including constructed original and sign-flipped cases, all guarded outcomes agreed with exact direct arithmetic. The squared polynomial with only the two radicand-domain guards accepted 738 false probes. The manually typed author's two-root example from [Open Resources for Community College Algebra §6.4](https://spot.pcc.edu/math/orcca/ed2/pdf/orcca-screenpdf.pdf#page=402) yielded p=9; the sign-flipped version kept the same elimination polynomial but had no solution. [Lamar's algebra notes](https://tutorial.math.lamar.edu/classes/alg/solveradicaleqns.aspx) give additional standard context on extraneous roots.

These experiments verify typed execution and candidate guards. They do not train a model, solve arbitrary radical systems, or test extraction of signs and exclusions from natural language.
