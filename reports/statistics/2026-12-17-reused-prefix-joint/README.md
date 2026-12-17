# Joint tail bounds after a useful wide prefix

The replay tests the useful wide partial result as an anchor for
an unissued, quantized matrix tail. It uses 48 ConvNeXt V2
source rows and a learned W8 GEMM panel, as well as six Wan
source regions with learned W8 filters for implicit im2col and
temporal Winograd. Each uses INT4, INT8, E2M1 and E4M3FN.
Both modes preserve the fixed decoded weights. The value used
for the guard is the useful wide prefix and its unchanged bias.
The vector receiver is a diagnostic RMSNorm on the GEMM output
or on the convolution's temporal difference. It is not the
difference between two independently normalized Wan vectors.

## When a joint source statistic has no extra information

Let a wide prefix produce \(a\), and let \(W\) be the fixed
suffix map. The original affine output is \(a+Wx\), with raw
suffix \(x\), and its perturbation is \(We\) for the residual
\(e=q-x\). The guard compares perturbation energy with a
tolerance-dependent multiple of the reference energy plus the
normalization epsilon. The control based on two separate
operator norm bounds maximizes \(\|We\|^2\) independently of
reference cancellation.

With only the source Gram and a cap \(\sigma\) on the operator
norm, these two extremes really can occur together. For nonzero
source vectors and cap, this holds when
\[
  \min(1,\|a\|/(\sigma\|x\|))
   \ \ge\ {|\langle x,e\rangle|\over \|x\|\|e\|}.
\]
The replay gives sharp norm-model constructions with at most
two receiving dimensions. Outside that regime a one-dimensional
concave evaluation bounds the signed decision jointly. All
3,840 GEMM decisions over the prefix orders, formats and five
tolerances are in the simultaneous-extrema regime. The source
cross product alone cannot tighten their worst-case norm-model
bound. This statement concerns what that norm model permits.
The learned weight matrix adds information.

## Using the learned receiving geometry

At fixed \(W\), let \(C=WW^{\mathsf T}\), and \(G\) be the two-source
Gram. The uncertainty can be represented as \([Wx\ We]=C^{1/2}Z\)
with \(Z^{\mathsf T}Z\preceq G\) and \(Z\) supported on the range
of \(C\). When the kernel of \(W\) has at least \(\mathrm{rank}(G)\)
dimensions, the least-norm preimages and that kernel realize
every point in this set. A positive semidefinite two-by-two
multiplier gives an upper bound on the signed guard. Grouping
the covariance spectrum into bands gives a conservative
geometry with a few measured anchor energies. A static bank
of multipliers makes the live tests linear in the three source
Gram entries and those anchor energies. It stores coefficients
in dyadic form, rounding outward on each feature. For the
signed cross product it retains both rounding directions.
The numerical replay checks these bounds under binary64 source
and weight evaluation. Native reduction roundoff remains open.

For the INT8 ConvNeXt case at absolute RMS 1/16, with its first
K256-equivalent block computed wide, all 48 original rows
satisfy the true tolerance. The separate bound admits six.
The compiled banks using four and sixteen projections of the
already computed prefix admit 13 and 20, respectively.
The full-spectrum comparator with a multiplier restricted to a
diagonal form in the signed basis gives 27. It is a comparison
bound. For E4M3FN after two wide blocks at 1/64, separate
admission is 18 and the sixteen-projection bank admits 24.
For either Wan lowering in the natural prefix order none
of the tested candidates is admitted at 1/16, 1/32 or 1/64
even by the full-spectrum comparator. This result is for the
declared diagnostic receiver and those captured windows.

## Look ahead while preserving a wide issue

The scheduling model keeps operands resident and reserves the
wide issue times. A batch first executes its useful exact
prefixes. The observer pays for source moments, a 128-lane
anchor norm, and any extra projections and their squares.
Run the guard only when its scheduled decision can arrive by
the reserved suffix start. The suffix uses the narrow result
when admitted, or starts wide by its reservation. An induction
on suffix order protects the original wide completion times.
The buffer inventory is 512 B of FP32 anchor state per live
cohort. Prefix export also uses 512 B per probed cohort.

In one sampled resident-operand scenario for the INT8 ConvNeXt
rows at 1/16, eight live contexts use 4,096 B of anchor state.
At one slot per matrix issue, 2,048 observer products per slot
and four scalar decision slots, the all-wide schedule completes
at slot 288. The separate test finishes at 276, and the
four-projection compiled test at 262, admitting 6 and 13
suffix switches respectively. Both export 24,576 B of prefix
values. The compiled test charges 104,640 observer products
rather than the separate test's 55,296. In addition it has
6,528 scalar table products, modeled through the declared
four-slot decision stage. This is a joint accuracy and
residency control with explicit service assumptions. Weight
reloads, input conversion, actual resource contention, device
energy and model task quality remain unmeasured.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50082504277)
checks 4,946 numeric enclosures, 240 service controls, 240
captured input/format pairs and 48,384 paid schedules.
The first attempt exposed an endpoint clamp, and the second
ran its comparisons before evidence serialization rejected
a numerical-library boolean. The two successful runs agree
on overlapping numerical results after reporting the full
anchor reduction charges separately. The [archive index](index.json)
binds the frozen inputs and all four logs. Use the pinned
NumPy dependency and SciPy 1.18.1, then run
~~~
OPENBLAS_NUM_THREADS=1 python scripts/audit_reused_prefix_joint_bound.py \
    --output results/reused-prefix-joint
~~~
