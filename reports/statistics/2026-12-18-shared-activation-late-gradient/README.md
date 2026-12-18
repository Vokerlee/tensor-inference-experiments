# Saved activation for a genuinely different late GEMM

Use 48 exact-BF16 source rows and the same learned ConvNeXt V2
FC2 panel as the previous observer studies. No versioned native
backward trace was identified in the experiment registry. Use the
declared masked quadratic loss `L = sum(i in S) ||Y_i||²/2`,
where `Y = XW + b`, so the late incoming gradient on a selected
row is its exact forward output. Six rotated 16-row supports and
one dense support define the possible late queries. The support
is unavailable when activation records are committed. This is a
controlled gradient fixture using real learned operands, not a
claim about a native loss or a training trajectory.

Save contiguous four-row groups in exact BF16 or K256-scaled
INT8. Set two or four exact groups, then compare fixed prefix,
largest input residual, and largest product of input residual
and already computed output norm. Each online policy retains
the highest fixed number of seen scores, demotes an exact group
when needed and can never promote a previously compressed group.
Exact ranking of residual energy times gradient energy uses the
learned output without a new matrix product. The output score
is a proxy, with the same late-support information as the other
online policies. Its actual work includes previous forward
computation common to all routes, candidate residual/statistic
work, and any repacking after a demotion.

The strong software controls enumerate every allowed subset
with full information about sampled operands and the declared
query family, either before the actual support is disclosed or
with that support known. They can retain fewer exact groups within
the same quota because preserving an exact group can remove an
error that previously canceled another. A separate software control
optimizes coupled error when both paths use the reconstruction. A route that actually waits to
learn the mask without upstream recomputation must reserve
the original rows until disclosure. Price its raw peak separately.
For the same software placements, compute the minimum number of
early hint values that make every late query safe, using exact
set cover over the seven supports. Compare this ideal hint with
one concrete bit announcing whether the support includes group 0.
A hint must arrive before raw state is irreversibly released.
Use fixed INT8 and exact BF16 as additional endpoints. The
backward quantity is relative Frobenius error in the actual
weight-gradient product for each declared loss, using the
exact forward output. Also report what changes when the forward
uses the compressed activations and therefore changes the
incoming gradient. In that case compute both effects exactly
in the declared real fixed-lattice arithmetic.

We price one complete raw/encoded group during an out-of-place
transition and track peak occupied bytes through online admission
and demotion. Shared weights, the gradient input and the readout
accumulator are common and outside the activation pool. This
analytical pool model does not measure overlap, bank timing,
upstream recomputation or physical target throughput.

## Results

Worst relative Frobenius gradient error over the seven supports,
with INT8 for groups that are not stored exactly:

| Policy | Two exact groups, fixed incoming gradient | Four exact groups, fixed incoming gradient | Four exact groups, changed incoming gradient |
| --- | ---: | ---: | ---: |
| Fixed INT8, no exact groups | 1.0977% | 1.0977% | 1.1276% |
| Static exact prefix | 1.0844% | 0.9695% | 0.9955% |
| Residual-energy choice | 1.0021% | 1.0021% | 1.0306% |
| Forward-weighted choice | 1.0977% | 1.0021% | 1.0306% |
| Exact software, one placement for every query | 0.9453% | 0.8542% | 0.8800% |
| Exact software, disclosed query | 0.6941% | 0.4483% | — |

The forward-weighted rule does not improve the residual-only rule.
At four exact groups, the fixed prefix beats both online rankings.
The difference between query-independent and query-disclosed
software persists even with exact search under the same retained
representation budget. If the forward also uses the retained
reconstruction, the actual gradient changes and the error in this
fixture increases. The separately optimized shared software chooses
the same subset as the fixed-incoming optimum here.

At tolerance 1/128 (0.78125%), two exact groups require at least
**three** preannounced actions, or **two bits** with a fixed-width
hint. Four exact groups require **two** actions, or **one bit**.
An exact two-action codebook with four allowed exact groups uses
groups `{2,3}` for queries `{0,1,6}` and groups `{0,1,5,8}`
for queries `{2,3,4,5,6}`. All indices start at zero. Query 6
appears in both action safety sets and can use either message.
The concrete bit indicating whether group 0 belongs to the late
support also admits a suitable two-action codebook at this budget.
At 1/64 no hint or exact group is required with INT8. At 1/256,
some supports cannot meet the tolerance even with the support
known; increasing only the message width cannot help. Neither
of the tested INT6 or INT4 menus can cover every support at
1/128, even with full disclosure.

With INT8, a four-row group takes 3,096 B compact or 6,144 B
exact. Allowing four exact groups yields at most 49,344 B
committed payload. The common arena quota including the
out-of-place transition allowance is 58,584 B; the analyzed
four-group online policies peak at 55,488 B. Holding all exact
rows through a truly late reveal would need 73,728 B before
any transition. It must use outside backing or recomputation
to honor this capacity. These are footprint comparisons;
source recomputation, port overlap, and cost of obtaining
the early hint from real execution are outside the model.
The successful hint concerns the fixed incoming gradient and
seven declared queries on one captured activation cohort.

From the repository root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-shared-activation-late-gradient/replay.py --output /tmp/shared-activation-late-gradient.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50319657492)
checked the outer-product identity, cancellation, online peak controls,
exact subset search and the minimum covering comparison. The earlier
control runs completed; the final run preserves the shared results
and adds hint coverage. [Evidence](evidence.zip) contains per-support
errors, placements and hints. The [hosted log](hosted-log.json.gz)
preserves provenance.
