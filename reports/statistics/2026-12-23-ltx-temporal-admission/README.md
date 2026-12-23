# LTX temporal projection admission

**Decision.** Prioritize local partial sums on this cut. The ordinary
matrix path can produce the same compact state as concurrent correction.
More importantly, neither cut ever requested the second step. In this
sample a single fine projection with checked replay made the auxiliary
path unnecessary. The role of the correction under actual scale changes
remains untested by these four captures.

[Prediction before the run](../../../data/ltx-temporal-admission-20261223/README.md)
· [Numeric and schedule records](result.json)
· [Earlier SiLU transfer](../2026-12-20-ltx-silu-conv-precision-transfer/README.md)
· [Input provenance](../2026-12-02-ltx-native-convolution-captures/README.md)

## Two temporal outputs share one decision

The input has two temporal positions. The decoder repeats the edge
positions when padding. Thus the two temporal windows contain the same
source positions with different multiplicities. For a common spatial
location their maxima agree. Write X and Y for the respective integer
spatial windows after rounding at the final scale. Write L, C and R
for the three temporal weight slices. Form the shared contribution
X L + Y R. The two outputs add X C and Y C respectively. This needs
four separate products in place of six. Every competitor has this
reuse, including the waiting control which can concatenate the two
inputs to C under one weight program.

Use the frozen per-output signed INT8 weights and row-wide dyadic
step. The first frame supplies a candidate fine step. An ordinary unit
can issue the coarse codes and the ternary difference in two issues.
The paired path issues both together. The same 32-bit main field and
24-bit correction field suffice. Even 9,216 differences against
signed byte weights sum to at most 1,170,432 in magnitude. The fine
or coarse prediction controls store only the predicted projection.
When a step is wrong, recompute its missed rows directly from the
original activations. The paired and serial controls can also replay
a jump beyond both supported steps.

## Exactness and variation

| Receiver call | Resolution | Spatial windows | Step throughout | Integer differences | Relative L2 vs native |
|---|---:|---:|---:|---:|---:|
| 1 | 256 | 64 | 1/16 | 0 | 0.00199547 |
| 3 | 256 | 64 | 1/32 | 0 | 0.00168445 |
| 1 | 128 | 16 | 1/16 | 0 | 0.00194533 |
| 3 | 128 | 16 | 1/32 | 0 | 0.00176196 |

The integer comparison covers 40,960 output entries with the direct
channel-major 3D convolution. The check compares both substencils
panel by panel, reconstructs all padded patches exactly and verifies
the native output consistency bound on each loaded weight slice.
Native drift includes bias and rescaling of the integer reference.
No end-to-end video metric was measured.

All 160 locations use the first frame's step. For instance, call 1
at 128 has an earlier maximum at most 6.1875, while the later maximum
reaches 6.75. Both are below 126/16 = 7.875. Stability of the step
does not require equal maxima. Each call even admits a constant
step across these samples. Choosing that constant from these results
would be retrospective calibration. The two resolutions reuse one
clip and neighboring windows overlap, so a frequency estimate for a
population of independent videos would be unjustified.

## Projected completion through both output writes

The primary result is for resolution 256. Both calls have identical
service counts. The assumed interval is 2,048 ticks for 64 rows
and 512 for 16. All entries are model ticks from availability of
the first frame through the last output write.

| Resolution | Return rule | Wait | Predict fine | Predict coarse | Serial pair | Concurrent pair | Ordinary oracle | Augmented oracle |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | Each K | 95488 | 94336 | 95488 | 95104 | 94816 | 94144 | 94144 |
| 256 | Local | 36416 | 35264 | 36416 | 35936 | 35552 | 35264 | 35264 |
| 128 | Each K | 23968 | 23760 | 23968 | 23880 | 23880 | 23728 | 23728 |
| 128 | Local | 19424 | 19216 | 19424 | 19336 | 19256 | 19184 | 19184 |

The first five columns of times are executable policies. Before
disclosure, fit the largest L prefix and then the largest C prefix
within the interval, reserving the first R program. The mode stays
fixed. A later miss changes only replay. Controls with both fields
are allowed but unnecessary here. At 256 with retention, concurrent
projection saves 384 ticks against issuing both separately but takes
288 ticks longer than predicting fine.

The last two columns minimize retrospectively over all 0 through
72 panels of each early product and independent modes, also allowing
an early command to finish past disclosure. These bounds cannot choose
a causal controller for an unknown clip. The ordinary menu includes
waiting, each single prediction and the serial pair. The augmented
menu adds the concurrent pair. A comparison of the exact lower
envelopes of max(early, gap) + remaining finds no integer gap with
a strict augmented advantage. On this trace each paired prefix
has an ordinary fine alternative with no extra issue, smaller state
and no misses. Both frozen predictions survive within the menu.

## Resource contract

- One K128 by N128 integer array, 256 B per tick for the argument
  and result paths separately. A 16 KiB weight block is streamed
  and programmed in 64 ticks. It occupies the argument path. One
  input row takes one tick, including an implicit im2col gather and
  inline rounding from 128 BF16 values. Concurrent issue assumes
  the two byte fields can be generated and consumed together.
  Serial issue uses two ticks. All nine offsets and eight channel
  groups are priced, including padded zeros. No gather conflicts,
  additional weight setup or bank turnarounds are imposed.
- Each frame costs eight transfer ticks per spatial site and one
  vector window reduction tick. The second post-SiLU frame arrives
  independently after four vector passes of 128 scalars per tick.
  This release is assumed, not recorded. The next frame is staged
  only after both release and the early phase. All paths preprogram
  one guaranteed R block ahead of the boundary. One context survives.
- A homogeneous command may overlap programming the next weight
  panel with the internal partial write and read. It pays the larger
  time at each boundary. Local retention keeps the partials in
  scratch through those boundaries. A phase change parks the early
  fields. Valid rows are gathered at disclosure, dropping stale
  ones before a selective replay. A fine selection from the pair
  reads the correction and consumes one vector tick per such row.
  C reuses programming across both frame operands after disclosure.
  Ordering between commands is fixed. No cross-command overlap
  beyond the specified preprogram is inferred.
- The result ledger allows two full scratch fields, two parked
  records, four separate products, two FP32 outputs, scales and
  bias. The 64-row scratch occupies 64 KiB of the 128 KiB allowance.
  Both storage ledgers are in the result. The 64 MiB backing store
  can hold the input, output and the three streamed N128 weight slices.
  Read four products, use five row-vector ticks for the shared sum,
  two residual products added to it and two scaled and biased results,
  then write both. The interval ends at the panel boundary.
- The estimate concerns an execution contract. Further interleaving,
  independent ports, different im2col layouts, combined temporal
  weights or a later vector consumer can change completion. The
  model supplies no measured device acceleration.

## Reproduction and limits

[Hosted replay and four checks](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51288182491)
used the same code as commit `bc4256e59c610eec4e4fd348b02434989ed97b45`.
The [workflow](../../../.github/workflows/ltx-temporal-admission.yml)
pins the Python environment and installation of NumPy from requirements.
It uses only bounded, hash-checked slices of the pinned public checkpoint.
No new model is instantiated. With the same dependencies and environment
from the repository root run

```sh
export PYTHONPATH=scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_temporal_projection_service.py -v
python scripts/ltx_temporal_admission.py --out /tmp/ltx-admission/result.json
```

The tests include an event replay against the pricing formulas,
dense comparison of small piecewise envelopes, rounding and a change
of unseen flags that must not alter admission. The retained result
has SHA-256 `4a439b2b6ef1ec9988f3fc9dfe05864444595b56a1e99f95cf8601dfbd2df164`.
Reopen the arithmetic proposal when an independent workload exhibits
scale changes exposing real replay service after the best ordinary
schedule. The present samples cannot establish that need.
