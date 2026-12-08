# Frozen learned notation and graph stack for two-variable equations

Uses previously learned adjacency, unary role, bracket depth, binary priority, affine transitions, and typed rank/pivot modules. No weights changed. The host tokenizes x and y, preserves identity with an ordered occurrence stream through unary expansion, and assembles typed nodes; no exact AST or equations oracle at inference. Inputs are two bounded ASCII formulas with variable names x and y. No unsupported glyphs, arbitrary variable names, implicit variable products, inequalities, or natural-language claims. The learned backend explicitly rejects nonlinear and undefined subtrees.

Preregister 60/60 complete results per seed; independently verify explicit tokens and x/y scoped typed traces, row residuals, minors, rank and solution, or exact refusal stage/reason. Panel has 48 fresh signed/implicit compatible systems, six malformed strings, and six mathematical edge cases. Actual reference AST runs only offline.

## Result: PASS

**60/60 exact full results per seed**. All 48 input systems, six syntax refusals and six mathematical edge cases matched the independent reference end to end, including the certified intermediate computation. Both parallel children used about 206 MiB sampled peak RSS and approximately 12 seconds of audited computation. This is a small held synthetic panel. It shows exact execution in a bounded ASCII grammar, not broad meaning understanding or support for arbitrary equation forms.

Example: `python experimental_rational_system.py --infix '["x+y=5","2(x-y)=2"]'` produces x=3, y=2. Typed matrix inputs remain the default experimental CLI mode; neither path changes the main system.
