# Does an already available GEMM prefix certify a narrower LTX skip?

The [norm-only replay](../2026-12-20-ltx-skip-precursor-bound/README.md)
has little information about the future signed projection.
The full gated projection can admit narrower residual data
but is available only at the end. This compares those controls
with a partial accumulator and a scalar bound on its unread
suffix. An additional GEMM is not part of the tested policy.

## Frozen cut and arithmetic

Choose two nonidentical projections with fixed N128 panels
0 and 31. Use block 3 self-attention output at denoising
steps 0 and 49, and block 15 feed-forward output at steps
0 and 24, on all four archived positions per call. The extra
feed-forward width supplies a separate K dimension. The replay
fetches only four bounded weight slices, 10 MiB in total, from
the pinned public checkpoint using exact HTTP ranges. It checks
the index digest and shard identity from the capture, reproduces
the fixed W8 rounding from BF16 weights, and verifies the
complete FP64 result against the archived reference.

Use an ascending-K FP32 accumulator with exact widened
BF16/POT-W8 products. Save its values at half K and seven
eighths of K, both full K256 group boundaries. Continue to
the final value and separately report the agreement of its
BF16 round with the archived FP64 accumulation. The receiver
multiplies by the captured BF16 gate, rounds to BF16, and adds
the original or narrowed skip before its final BF16 rounding.
The fixed-W8 research path omits the native bias, as does
the matched archive. The test does not authorize its use as
the native LTX projection.

For each unread K256 group use an outward FP32 input norm
and the static maximum per-column norm of the W8 block.
Sum their products for one conservative scalar radius per
panel. Include the FP32 continuation error proportional to
the absolute prefix plus the tail bound. Apply the bound
around each signed prefix value and propagate it through
projection and gate rounding. The suffix descriptors are
given at the prefix boundaries. In a physical path they
require the already-staged suffix to have been reduced, or
an earlier path that carries those data. Their production
and metadata reads do not fit automatically in the issue
window.

Compare the norm-only control, the signed interval, the same
prefix collapsed to a single symmetric cap from the preceding
menu, the final magnitude, and the exact receiver error
oracle. Check all finite BF16 addends in each allowed
interval against raw, INT8 and INT4. This exhaustive interval
evaluation is the software audit and does not price a cheap
hardware certificate. The observed gate products must lie
inside the interval. First use panel-local relative RMS budgets
of 1/128 and 1/256 against that panel's raw skip. This tests
the additional restriction of giving every panel its own
budget. Then use the original full-row budget at both limits,
keeping the other 30 panels exact. Sum the squared errors
across the two examined panels. Compare against all nine
fixed raw/INT8/INT4 combinations that pass both archived
steps, as a strong static control. The joint comparison does
not infer any result from a hypothetical format on the
other 30 panels.


## Physical interpretation

The exact skip stays resident until the prefix decision
and can be read unchanged on refusal. Even with free
certificate and encoding arithmetic, a conversion after
the prefix needs to read 256 B and write the rounded-up
packed record before releasing the raw slot. This optimistic
model charges those operations at 256 B/tick, assumes
one K128 packet issue per tick and a readable accumulator
at the split. Count the raw and new records during the
transition and charge the late packed read. Any time remaining
before the receiver is a window for another owner, not a
demonstrated shorter schedule. A quantized mode with a
usable interval still needs a price for its controller and
an actual competing allocation to justify it.

## Results

The sequential FP32 replay agrees with the archived
BF16-rounded projection on 4,094 of 4,096 checked lanes.
The gate and residual checks use the matched sequential
replay on both sides. Every signed interval encloses its
observed gate product. The stricter panel-local test permits
neither INT8 nor INT4 in any of the 32 checked panels,
even with exact future error.

Under the original full-row budget and with all other panels
exact, a narrow choice becomes possible. Each cell below is
the number of eight rows for which the method selects a narrow
panel.

| Geometry | Relative budget | Norm only | Half-K symmetric cap | Half-K signed | Seven-eighths symmetric cap | Seven-eighths signed | Exact future error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attention K4096 | 1/128 | 4 | 8 | 8 | 8 | 8 | 8 |
| Attention K4096 | 1/256 | 0 | 0 | 8 | 8 | 8 | 8 |
| Feed-forward K16384 | 1/128 | 0 | 4 | 8 | 8 | 8 | 8 |
| Feed-forward K16384 | 1/256 | 0 | 0 | 8 | 7 | 8 | 8 |

Every signed selection narrows panel 0 to INT8 and leaves
panel 31 raw. The exact-error oracle makes that same choice.
There is no INT4 selection. The same fixed INT8/raw mask
passes both steps at both budgets and attains that payload
without a prefix observation. The signed accumulator improves
the early numerical certificate, including 16 of 16 rows
at the stricter budget where its symmetric half-K cap permits
zero. It does not show an activation-dependent choice that
beats the strongest fixed mask in this family.

The chosen payload drops from 512 to 416 B for the two
panels after conversion. With both versions present it
temporarily needs 672 B before metadata, and the total
transport increases from 512 to 832 B. In the optimistic
issue model, conversion at half K leaves at most 14 or 62
ticks between release and the late read, depending on K.
For seven eighths the corresponding margins are two or
14 ticks. Even the optimistic model cannot reduce the
pre-observation footprint or single-read traffic.
A further test of these formats needs a real later consumer
of the released space, multiple charged rereads, or a held
input family for which the mask actually changes. The test
does not establish a benefit from a separate projection
observer or an extra arithmetic pass.

## Reproduction

The [two hosted replays](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50659582767)
used Python 3.12.16 and NumPy 2.5.4 from
[snapshot/ltx-skip-prefix-interval-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/20a793a6bf93cdf635ce7307857022138fbe92f7).
The [result ledger](result.json.gz) includes range hashes,
fixed masks, continuation bounds and modeled conversion times.
Run both cases with the pinned capture attached.

```sh
python3 scripts/check_ltx_skip_prefix_interval.py --case attention --output /tmp/ltx-attention-prefix.json
python3 scripts/check_ltx_skip_prefix_interval.py --case ffn --output /tmp/ltx-ffn-prefix.json
```
