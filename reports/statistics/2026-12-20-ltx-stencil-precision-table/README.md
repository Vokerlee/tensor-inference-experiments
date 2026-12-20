# A static precision table for LTX source stencil classes

The [position-dependent replay](../2026-12-20-ltx-spatial-precision-masks/README.md)
found an offline per-site solution at 1,536 B. The
[pre-write observer](../2026-12-20-ltx-causal-mask-observer/README.md)
failed part of the downstream convolution contract. This study
checks a stronger compiler alternative. Group the source sites
by exactly how the following convolution reads them, then choose
one storage mask for each group before seeing the held capture.

## Frozen comparison

For each source site and each output site that reads it, record
the set of its 3D taps. Preserve repeated temporal edges and
exclude spatial zero padding. The sorted list of nonempty tap
sets is the source class. It depends only on geometry. A source
has one common mask for all its readers. A table holds one
14-bit mask index per class. Charge its aligned 32-byte line
against the 1,536-byte budget and two ticks per row for
selecting and reading the entry. The best common mask from the
larger, 1,664-byte arena keeps its original service. The offline
per-site control uses its original 32-byte tag and three ticks.

Reuse the exact exponent, raw and lower-precision masks in the
connected parent. Keep the saved inverse RMS, finite BF16
affine and SiLU, nonlocal 3D patches and one native N128
receiver panel per cut. Require the existing 1/32 absolute
RMS limit at SiLU and 1/256 row-relative RMS limit at the
convolution, using the matched wide finite reference. First
screen each class mask on every source in its class for local
error, capacity and a 397-tick limit. Then search over the
coupled output errors. Use a fixed start from each one-wide
mask and the published larger common mask. Run at most
twelve alternating coordinate passes. Directly evaluate the
assembled field and every receiver to check the chosen table.

Freeze the calibrated 128 table and reuse the exact same
class keys and masks at 256. The search at 256 is a separate
retrospective control with knowledge of the held field. This
is a finite witness search; an unresolved or failing case is
not an impossibility proof for all tables. No runtime
observation, data-dependent mask, rollback, or extra GEMM
is charged or needed by the table method itself.

An ablation uses only raw, E4M3 and INT4 records with fixed lengths.
It repeats the same selection and holdout procedure, ruling out
size changes caused by exact exponent coding. The allowed mask IDs,
rather than the physical table size and lookup price, change.

## Results

The two geometries yield the same 18 stencil keys. The fitted
128 table meets both contracts on both cuts at 1,536 B. The table
fitted retrospectively on 256 also meets both at that budget.
All four witnesses take 397 modeled ticks. The held oracle takes
394 ticks and the larger static control takes 388. At equal
1,536 B, the observed end-of-retention time gap between a
field-informed policy and the fitted table is three ticks.
This comparison grants the selector its information for free.
The table witness only demonstrates a compiler alternative when
the field used to fit it represents the deployment input.

| Cut, held 256 capture | Frozen peak, B | Frozen SiLU failures | Frozen convolution failures |
|---|---:|---:|---:|
| Convolution → SiLU | 1,568 | 0 / 128 | 7 / 128 |
| Residual → SiLU | 1,600 | 0 / 128 | 1 / 128 |

The frozen tables violate both capacity and the downstream error
contract even though their class keys and SiLU results still pass.
The formats may retain correct local behavior while changes in
neighboring source activations alter the receiving sum.

## Fixed-length ablation

All frozen fixed-length tables retain a 1,504 B peak and 392 ticks
at 256, with zero SiLU failures. The convolution still misses
the limit at four sites after the first cut and three after the
residual, out of 128 each. This isolates an accuracy failure
after the physical overflow is removed. Retrospective fitting
within the same fixed-length menu satisfies both contracts on
both cuts at 1,504 B and 392 ticks. The smaller menu changes
the coordinate search trajectory and finds a cheaper witness
than the unrestricted search. This is a comparison of found
witnesses, without an optimum claim for either search or for the
archived per-site selector.

The recoverable capacity relative to the larger common plan
is 160 B on this captured field. Attaining it causally on held
inputs still needs a receiver-aware decision or a stronger
compiled table. The two resolutions reuse the same source
clip and decoder timestep. The result is a local reservation
and finite N128 receiver check. It does not measure video
quality, full-layer service or a device implementation of
the class lookup.

## Reproduction

[The fixed-length replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50663883610)
reproduces the unrestricted results of the
[first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50663695396).
It uses `snapshot/ltx-stencil-precision-table-20261220` at
`edd66bf034d03cf71bc516e14bef8bcfb8ebbaa4`.
[Archived outputs](result.json.gz) include both designs,
receiver checks, input manifests and the selected tables.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/ltx_stencil_precision_table.py --output /tmp/ltx-stencil-table.json
```
