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

## Results

The [bounded CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50641408989)
records both individual templates and their concatenation at rank 48
in all nine cohorts. Consequently a shared exact row-axis basis needs
48 components. Storing both full precomputed 768×128 responses would
cost 393,216 B at BF16 or 786,432 B at FP32. The complete original
BF16 activation costs 73,728 B. These are payload sizes before
workspace or output placement.

| Policy | Activation peak | Held BF16-output error | FP32 / BF16 passes |
|---|---:|---:|---:|
| Static BF16/INT8 stripe layout | 55,440 B | 0.374–0.456% | 16 / 16 each |
| Rank 15, one frozen basis | 55,168 B | 3.333–4.634% | 0 / 16 each |
| Rank 15, per-cohort basis | 55,168 B | 1.166–1.528% | 0 / 16 each |
| Rank 16, one frozen basis | 58,432 B | 3.278–4.553% | 0 / 16 each |
| Rank 16, per-cohort basis | 58,432 B | 1.071–1.400% | 0 / 16 each |

The denominator counts two queries for each of the eight held cohorts.
The static table uses the previously selected common layout. It is
a hindsight numerical control under the same rounding, with no
claim of frozen transfer from one cohort. The threshold is 0.78125%.

At rank 16, the optimal rank-limited relative residual of the
concatenation before rounding is 1.013–1.208% in the eight held cohorts.
Each output is divided by its own reference norm before concatenation,
so if both errors were at most 1/128, their combined relative error
would also be at most 1/128. Thus even a per-cohort rank-16 reconstruction
of both pre-round outputs cannot meet both tolerances. The table
separately verifies the specific FP32/BF16 rounded outputs. It does
not extend the singular-value bound automatically through rounding.

Both 48 and 16 rows occupy one K128 group in the fixed late matrix
geometry. Even optimistically treating a projected operand as a
native matrix input, rank 16 adds 96 early and 16 late logical
vector issues for the projections, alongside the same late product
geometry. Those are issue counts for a favorable mapping, not
device cycles. Port traffic, FP32 arithmetic implementation and
additional workspace would still need pricing for a numerically
viable candidate.

This rules out choosing a small common row basis solely because
the gradient family has two global coefficients. Reopen this
design when a graph supplies a common low-dimensional row space
known before the producer, or when a previously available sparse
support actually removes a late read. The diagnostic loss templates
do not establish such an early signal for training.
