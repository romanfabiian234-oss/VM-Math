# Widen a 3×3 solve only at an exact bounded write

Compare fixed 16, restart 8→16 on exact overflow, and width promotion exactly where a learned row is ready to commit. The dynamic variant imports its own validated transient row and continues with previously completed rows, not with another problem's certificate. When a final row division overflows, rerun only that division at the chosen wider bit width. The support and learned pivot/rank are identical. Current narrow system is not a general symbolic solver and large true outputs still refuse.

Before execution: 100 fresh integer systems, with 52 stress, 20 small, 16 provably beyond-width outputs and 12 dependencies. Full 100/100 equal independent numerical trajectories at the ultimate admissible width in both seeds, exact reported promotion phase, and strictly lower measured work and 5% faster each seed than whole restart for efficiency acceptance. Fixed-wide timing is a separate comparison.

## Result: PASS

All three modes in both seeds matched **100/100** ultimate-width certificate traces and refusal results. Dynamic mode promoted on exactly 38 original boundaries and reduced measured mixed arithmetic operations **4,249→3,934** vs whole restart. Times: dynamic 3.55–3.58 s, full replay 3.86–3.90 s, fixed wide 5.69–5.83 s. The 7.1% and 8.7% improvements over the matched retry meet the preregistered efficiency target on this mixed panel only; the fixed-wide comparison does not establish universal superiority.
