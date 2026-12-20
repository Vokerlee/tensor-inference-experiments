# Does a two-template weight-gradient contract reduce activation rank?

The [receiver-family certificate](../2026-12-20-gradient-receiver-certificate)
restricts a late weight gradient to scalar mixtures of two matrices.
The dimension of that matrix family and the dimension of the common
row-axis basis are different quantities. This test checks whether
the first is a usable predictor of activation storage on the same
FC2 archive. The two late templates are generated from the archived
operator's responses and are diagnostic loss gradients.

## Protocol

Reuse the nine cohorts and dense support. Preserve exact BF16 forwarding
to the early FC2. Count the initial four BF16 rows, a resident FP32 basis
table, FP32 projected state and a 64 B descriptor against the 58,584 B
arena. Compare with the known 55,440 B static BF16/INT8 stripe layout,
replaying its errors at the same final rounding points. Both byte limits
admit whole FP32 components only. The projective accounting grants
streamed in-place state updates and does not charge a separate workspace.
Also check the exact response sizes and whether rank compression changes
the number of K128 groups in the late BF16 matrix geometry.

Check modular ranks of the integer-scaled templates and their concatenation.
A full row rank is an exact certificate for the corresponding real
matrices. Check the two archived templates separately. Each template
must pass for a guarantee over their entire linear span to hold.
Use the leading left singular vectors of the concatenated, Frobenius
normalized templates in cohort zero as a frozen basis. As a stronger
information control, refit independently within each cohort. Project both
operands and store each projective operand in FP32, then compute the late
product with FP64 accumulation and evaluate after FP32 and BF16 output
rounding at the inherited relative Frobenius threshold of 1/128. Use the
singular-value tail of the equally response-normalized concatenated
outputs as a diagnostic bound for rank-constrained reconstruction before
rounding. The two rounding checks evaluate the specific policies;
the singular-value diagnostic applies before rounding and does not
characterize arbitrary nonlinear codes.
