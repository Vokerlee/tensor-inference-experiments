# Exact weight correction on dense Wan matrix issues

The [paid E4M3 replay](../2026-12-20-wan-fp8-precision-frontier/README.md)
compares both activation formats with the same E4M3-prepared weights.
This check asks whether a narrow issue can keep the archived W8
coefficients exactly and still save matrix issue time. It uses the same
three weight banks, the first N128 panel, and all 27 direct convolution
fragments per layer. The reference consists of the archived signed codes
and their binary exponents.

Each fragment has K256. A dense BF16 baseline uses two K128 issues.
The hybrid issues one K256 matrix product and at most one dense correction
for each K128 half. Count a half as requiring correction whenever any
weight within it must change. This is a fixed dense geometry with no
subpanel scheduling and no reordering across fragments. Use one issue-time
unit for either mode. The calculation grants zero time for encoding,
rescaling, residue delivery and accumulation.

## Representation controls

- **Previous route** uses the exact weight preparation from the paid replay.
- **Binary scale per half-column** grants independent power-of-two scales
  to both halves of each column and maximizes exact coefficients under
  each scale. Exact arithmetic enumerates all finite E4M3 magnitudes.
- **Individual binary scales** grant a separate power-of-two scale to
  each coefficient. The number of mismatches identifies the coefficients
  that still require correction under every binary scale. It is an
  optimistic scope bound with no metadata charge.
- **Arbitrary scale per half-column** allows an arbitrary positive real
  multiplier independently for each half-column. The largest nonzero
  archived magnitude fixes a finite candidate set, one multiplier for
  every positive E4M3 code. The other coefficients must be code multiples
  of that same scale. The check compares integer ratios exactly.

## Outcome

| Layer | Coefficients impossible under any binary scale | Active 16-by-16 blocks under individual binary scales | Half-columns incompatible with one arbitrary scale | K128 halves requiring correction under arbitrary scales |
| --- | ---: | ---: | ---: | ---: |
| 14 | 119,781 / 884,736 | 3,455 / 3,456 | 6,377 / 6,912 | 54 / 54 |
| 17 | 110,339 / 884,736 | 3,456 / 3,456 | 5,974 / 6,912 | 54 / 54 |
| 18 | 121,841 / 884,736 | 3,456 / 3,456 | 6,454 / 6,912 | 54 / 54 |

The previous preparation and the relaxed binary-scale controls have the
same mismatch support on these panels. Every arbitrary-scale half has
at least one incompatible column. Serial dense correction therefore
requires 27 narrow and 54 wide issues per layer against 54 wide issues
in the fixed BF16 plan. Even with free format work the narrow issue
cannot save matrix service under this geometry. If the narrow issue
has the time of one wide half, the two corrections together would have
to cost less than one wide half's service per fragment for a strict win
on serialized matrix work. The actual elapsed time depends on other
stages and on dependencies between fragments.

No activations enter the calculation. Matching coefficients is a
weight-only condition and does not establish equality after activation
quantization, changed FP32 accumulation order, or the nonlinear receiver.
The 16-by-16 support counts in the result are descriptive. A backend
that issues or packs partial tiles would require its own service model.
The check does not evaluate native INT8 activation and weight issues.

## Reproduction

Run `python3 scripts/check_wan_w8_correction_groups.py --output /tmp/result.json`
with NumPy 2.5.4 and the immutable captures named by the protocol.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50694194610)
produced the checked-in [result](result.json). The exact-weight result
is a separate failure condition from serialized partial rescale and
supplies no evidence about less restrictive approximate correction.
