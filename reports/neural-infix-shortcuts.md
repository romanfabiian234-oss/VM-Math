# Independent shortcut diagnostic for the frozen binder

Separate from training and the first held evaluation: 12 authored sign/scope triads. Each has two equivalent notations and one small meaning-changing edit. Score all three coefficient pairs together and separately. Test 20 malformed strings, report lexer refusals separately from collisions and confident false accepts. High confidence is measured at a fixed threshold (minimum of the two role probabilities ≥0.90); the threshold is not a safety policy. Do not tune weights or thresholds using this diagnostic.

None of the four checkpoints passed a complete triad (**0/12 each**), and only 9–10 of 36 individual formulas had the exact coefficient pair. Models admitted 8–11 of 20 malformed inputs, with 7–11 admitted at 90% or greater confidence. Four latent steps did not solve the out-of-layout or safety problem. A high softmax confidence and a non-colliding role pair are not proof of grammatical or mathematical validity. No deployment.
