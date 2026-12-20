# Exact FP32 feedback at a 256-byte transfer boundary

The [mixed exact-lane replay](../2026-12-20-feedback-exact-lanes/README.md)
found an approximate 127-byte ConvNeXt representation, but neither tested
causal guard could authorize it. This experiment retains the exact FP32
state and asks whether encoding alone changes the port demand. It moves the
[earlier LTX lossless-accumulator design](../2026-12-20-pooled-accumulator-tail/README.md)
to two different accumulation and receiver structures. The codecs are
controls for this transport decision.

## Exact obligation and controls

ConvNeXt uses the retained FC2 operands and K128/K256 boundaries of the
[parent replay](../2026-12-20-grn-fc2-feedback-precision/README.md). The
projection consumes the archived FP32 activations after applying the GRN
gain and the reconstructed weights from stored codes and scales. This is
not an integer accumulator or a BF16-by-unscaled-INT8 GEMM. Wan uses the
same direct convolution operands and the same four checkpoint positions as
in the parent. Both recurrences use the same ascending-K FP32 rounding order
as the preceding replay. Exact equality concerns the full words at the save
boundary and hence preserves the starting state for the deterministic
remaining arithmetic.

- Raw carries the 96 or 128 active words. The fixed control compiles a
  constant-bit mask and template per lane using only the calibration rows
  of each block/checkpoint or call/checkpoint. Any inconsistent word
  triggers raw fallback. Its table costs eight bytes per active lane per
  context. The payload results grant this table and grant out-of-band
  format and record length.
- The adaptive exponent codec retains the complete mantissa and sign
  while coding exponent offsets from a frame base. The signed-dyadic
  codec packs finite values as signed integer coefficients on one common
  power-of-two grid. Each uses a three-byte frame, an escape bitmap when
  needed and four bytes per escaped word. Both choose their best frame
  using the whole current row, with the selection work granted for free.
- Byte-shuffled DEFLATE is a software comparator. Its execution work is
  also granted for free. Each selected frame decodes to the original words.
  The codec smoke check includes both signed zeros, subnormals, infinity
  and a NaN payload. The hosted replay checks restored words by bit pattern.
- Transport charges each row separately at a 256-byte boundary. Raw can be
  selected without an extra beat. Variable-sized rows packed across
  separately addressed requests and any staging or decoder latency would
  require a distinct experiment.

## Held-out results

The ConvNeXt holdout contains 96 spatial rows at each of two checkpoints.
The Wan holdout contains 96 frame/checkpoint records across six calls.
A Wan zero-prefix control uses the convolution padding rule, the known
spatial position, cache length and tap order. It reads no recorded values
to choose the zero prefix. The replay verifies that every term outside the
geometric support has a zero input and every covered accumulator word is
positive zero in the specified recurrence.

| Representation | ConvNeXt smallest record | Wan smallest live record after geometry screening | Wan structural-zero records fitting one beat |
|---|---:|---:|---:|
| Raw active words | 384 B | 512 B | 0/6 |
| Frame of exponent offsets | 327 B | 435 B | 0/6 |
| Common dyadic grid with FP32 escapes | 344 B | 430 B | 6/6 |
| Frozen per-lane constant-bit mask | 330 B | 512 B | 3/6 |
| Byte-shuffled DEFLATE | 384 B | 512 B | 6/6 |

For each method, all 192 ConvNeXt and all 90 geometrically live Wan
held-out records still require two separately addressed beats. All six
Wan one-beat cases are predicted by padding alone. The fixed layout can
initialize them to positive zero without transferring feedback data when
the geometry and finite-input contract hold. This removes payload bytes;
timing effects would require a consumer and port schedule. The dyadic
codec uses 19 bytes even on those rows. This distinguishes known missing
terms from regularities discovered by reading the current FP32 state.

The bitwise codecs save some encoded bytes before rounding to the port
granularity. These operands give no reason to add the tested row-local
codec to that interface. A different packing boundary or a native
integer recurrence could change the decision. Such a comparison must
retain a matched exact contract and pay for the different addressing,
buffering and arithmetic.

## Reproduction

[Hosted CPU run 50648098180](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50648098180)
uses [snapshot/feedback-fp32-geometry-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/5dba41c03c844fdf14dfbf6feb2add5017daec2f).
The row ledgers retain checkpoint and calibration order in
[ConvNeXt](grn.jsonl) and [Wan](wan.jsonl), one line per cohort.

```sh
python3 scripts/fp32_feedback_transport.py --case grn --output /tmp/grn.json
python3 scripts/fp32_feedback_transport.py --case wan --output /tmp/wan.json
```
