# Uniform activation precision: a negative frozen headroom screen

Uniform A6 or A4 does not preserve the local error of the current A8 control on
the tested frozen convolutions. A6 increases output SSE by factors 5.22–14.40;
A4 by 73.45–323.32. This rejects a free uniform bit reduction in this scope,
not lower precision in every network or an adaptive method.

## Controlled comparison

The screen reuses twelve distinct saved SANA convolution geometries, first four
regions each. Prepared W8 codes/scales, FP16 coordinate state, K/column order,
inverse and bias remain fixed. Four cases per operator give 48 executions:

- `current8`: the original coherent signed-difference A8 source guard on the
  already integrated packed receiver.
- `component8`: standard full-range component A8 on selected packed orbits;
  unchanged coherent A8 on fallbacks.
- `component6` and `component4`: the same respective representations at
  universally fixed activation widths, with no per-model calibration or selection.

Packed orbits share one absmax scale over real and imaginary components. The
three-product fallback observes components and their difference, reserving one
rounding LSB so all issued codes fit the chosen symmetric range. Real coordinates
use their ordinary absmax. Bit widths are experimental controls, not a deployed
runtime decision.

| Policy | Output SSE / current8, across operators | Output SSE / reference energy |
|---|---:|---:|
| current8 | 1 | 0.0000167–0.00154 |
| component8 | 0.969–1 | 0.0000167–0.00154 |
| component6 | 5.22–14.40 | 0.000198–0.0177 |
| component4 | 73.45–323.32 | 0.00465–0.233 |

The intervals are extrema across twelve operators, not paired endpoint changes,
confidence intervals or whole-network quality scores. Full per-operator absolute
and normalized errors, maximum errors, output identities and work are preserved.
For orbits without packing, the reproduced A8 output words match the original
control exactly. The stronger component8 control repeats the earlier weak guard
benefit; that marginal improvement did not imply tolerance to much larger steps.

## What this establishes

A nearly flat improvement from a finer A8 guard does not establish that several
activation bits can be discarded. The larger intervention requires its own
measurement. Shared weight/state error and cancellation also prevent inferring
the complete error curve from one source-SSE measurement. Frozen local errors
still do not establish end-to-end semantic or image quality.

The native executor uses INT8 buffers and K256/N128 products in every case.
Smaller code values do not automatically pack memory, reduce transactions,
double K or prove multiplier bit gating. A practical lower-bit design would
still need paid encoding/packing/decoding, an explicit ISA/datapath contract and
quality validation. No energy or new quantization algorithm is claimed.

This exploratory source override emits a different logical grid, including two
component codes for packed orbits. The old three-code header schema is not
exported or presented as independently audited. Original prototype bytes and
their pre-execution hash are retained in the [complete capsule](statistics/2026-12-08-activation-precision-headroom/README.md).

The capped run encountered 105 soft `memory.high` events at a peak of
2,684,850,176 bytes. Hard-limit and OOM events are zero. Future analysis should
use these saved statistics; repeating the weight-heavy screen solely to compute
summary ratios is unnecessary. No model, capture or output tensor archive was added.
