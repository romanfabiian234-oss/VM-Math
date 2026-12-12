# What changing one number cannot tell us

Same 8,870 transcripts, graphs and exact signed terminal targets as [the provenance-policy study](README.md). Here the hypothetical observation is not a provenance ID. It is the response of a **fixed** graph to an exact mathematical perturbation. There is no language input, automatic source edit, independent physical measurement or assurance an intervention would be meaningful in prose.

Of the 8,870 cases, 7,275 admit two or more terminal functions. There are 302,001 **unordered graph pairs** with different terminal polynomials, counting ordered-DAG multiplicities; not 302,001 independent tasks. A missed pair means the two graphs agree on the indicated observation yet disagree as signed terminal functions. A missed transcript has at least one such pair. Stage observations include the terminal; intermediate polynomials are not used as target labels.

| Observation | terminal only, missed pairs / transcripts | all stages, missed pairs / transcripts |
|---|---:|---:|
| Raise each independent coordinate by 1, one at a time | 2,157 / 432 | 204 / 32 |
| Exact formal first derivatives at the anchor | 18,320 / 1,232 | 2,248 / 338 |
| All signed integer changes of any one coordinate | 1,644 / 314 | 96 / 24 |
| All signed integer changes of any pair of coordinates | 0 / 0 | 0 / 0 |

The finite one-step and derivative tests are **incomparable**. At the terminal, 513 misses occur only under +1, 16,676 only under derivatives, and 1,644 under both. With all stages, these numbers are 108, 2,152 and 96. The +1 observations are equivalent to forward differences since all anchors match. Each of the 24 all-stage axis failures has at least one zero observed result. This is not a general positivity theorem.

## Why support size is exact

Translate the difference polynomial by the observed vector x, writing D(h)=F(x+h)−G(x+h) over the integers. A probe changing only coordinates in S sets all other h to zero. Exactly those monomials whose variables are contained in S remain, without further merging of distinct monomials. The least number of independently varied coordinates needed to distinguish F and G is therefore the **minimum number of distinct variables in any nonzero monomial** of D, not total degree. Sufficiency follows because a nonzero polynomial of degree at most d cannot vanish on the Cartesian product of d+1 different values for each retained variable, by induction on variables. One can take positive displacements 1,…,d+1. Necessity follows by substitution. If F=G no perturbation exists. With stage observations take the minimum over the nonidentical stages. A formal derivative reads only linear terms, while a single +1 evaluation sums all powers on the corresponding axis. The audit builds every stage through exact sparse arithmetic in h and cross-checks final polynomials by independently translating their absolute-variable labels.

## Same observed markers, distinct graphs

1. **Terminal-only, all positive.** At (a,b,c)=(1,1,2), the observed instructions are 1×2=2, 1+1=2, 2+2=4. One graph gives ac+(b+b), the other bc+(a+a). Their difference (a−b)(c−2) vanishes on all three lines through the observation. At (2,1,3) the answers are 8 and 7. Intermediate observations can distinguish them.
2. **Every stage, zero present.** At (1,2,2), use 1×1=1, 1−1=0, 0×2=0. Both compute a² then a−a², then multiply by b versus c. The difference (a−a²)(b−c) vanishes on every line. At (2,3,2) the answers are −6 and −4. Negative re-evaluations are allowed; no stock profile.
3. **Outside the family, pair planes fail.** Six physically independent coordinates all equal 1. Both graphs compute r=a−b, s=c−d, t=r×s, then t×e versus t×f. Markers 1−1=0 twice, 0×0=0, 0×1=0. All stage outputs agree under any changes to at most two coordinates. The translated difference is a product of three differences on disjoint supports. Raising a,c,e by one gives 2 versus 1.
4. **Outside the family, all stages positive at anchor.** At (1,1,1), both compute ab, ac, u=ab+c, v=ac+b, w=u+v, then w+u versus w+v. Markers are 1×1=1 twice, 1+1=2 twice, 2+2=4, 4+2=6. The difference (a−1)(b−c) vanishes on every axis. At (2,2,1) answers are 14 and 13.

The last two are standalone counterexamples outside the scored family, not added observations. The execution domain stays division-free and signed; no assertion concerning exact-division guards or correlated variables. See `d12xa3_examples.py` for explicit ordered assignments and coefficient verification.
