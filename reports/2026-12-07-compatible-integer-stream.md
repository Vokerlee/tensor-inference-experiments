# Exact per-K reconstruction trades scaling work for retained state

The compatible integer operator now has an executed column-streamed F2 inverse.
All 48 frozen operators and 270 K/N groups retain their historical integer
results and final FP32 words. This closes a numerical scheduling gate, while
exposing a memory cost: the conservative collector retains six INT32 planes
for the current group and four separate FP32 planes for the ordered group sum.
It cannot simply inherit the existing six-plane scaled-FP32 buffer witness.

## Why the arithmetic boundary matters

Each group has one source exponent per window and one common weight step per
output channel. Sixteen coordinate products must be reconstructed and inverse
transformed as integers before applying those scales. Scale each complete 2×2
group result, then add groups in the historical FP32 order. This preserves the
same approximate operator across direct, one-axis and F2 implementations.

Moving a general FP32 scale before the inverse changes rounding. A unit-test
counterexample uses integer coordinates 1,000,001, −1,000,000 and 1 with scale
0.0031415927: scale-then-sum and sum-then-scale differ, even though all integer
prefixes are exactly representable in FP32. Therefore the old scaled-coordinate
collector is a different numerical contract. Such a difference may be acceptable
for inference, but requires quality evaluation rather than an exactness claim.

The stream consumes K group, transform column, transform row, then window.
Two vertical INT32 planes build one inverse column. Four spatial INT32 planes
retain the current K contribution; the first output column retires after
transform column 2 and the second after column 3. Each retired vector is
converted to FP32, source-scaled, weight-scaled and accumulated into a distinct
four-plane FP32 output. Source-only width certificates run before receiving
products and are reused across output panels. No receiving GEMM selects a mode.

This is the established inverse add graph with a specified typed boundary.
[Hattink et al.](https://sld.cs.columbia.edu/pubs/hattink_hpec20.pdf), Section III,
already describe inverse-before-channel accumulation and its memory/resource
tradeoffs. [Andri et al.](https://arxiv.org/html/2209.12982v1#S4.SS2), Section IV-B,
explicitly account for INT32 intermediate bandwidth and output-engine rates.
The current collector is a reference/control, not a new convolution algorithm
or an established PhD contribution.

## Exact replay and work

The new executor issues the required INT8 digit dots in column order. Each
completed integer group matches the historical INT64 oracle fingerprint after
an explicitly recorded carrier conversion; the actual stored result is INT32.
All source, exponent, filter and weight-step identities also match. Final FP32
values, including ordered K accumulation and bias, match the historical outputs.

| Check or operation | Complete frozen cohort |
|---|---:|
| Operators / receiving groups | 48 / 270 |
| Integer group values checked | 8,847,360 |
| Final FP32 words checked | 4,521,984 |
| Maximum checked integer prefix | 2,638,809 |
| Integer inverse scalar additions | 53,084,160 |
| FP32 ordered-group scalar additions | 4,325,376 |
| Integer-to-FP32 conversions | 8,847,360 |

Required digit-pair work, distinct prepared weight-bank bytes and digit
reconstruction counts match the materialized parent. The inverse uses 24
integer additions per window/output/group. Conversions, source scale operations
and general weight multiplications each occur four times per window/output/group,
instead of sixteen coordinate scalings. This fourfold reduction concerns that
operation stage; it is not a fourfold inference or energy improvement. The
compatible weight/source representation differs from independently quantized
post-transform A8/W8 and has its own previously measured approximation penalty.

## Result-side reservation

Let one plane contain M windows and 128 output lanes, at four bytes per value.
The collector retains ten such planes, plus one retired vector. Its implemented
offline provider also holds one full M-row coordinate matrix; a future provider
returning single vectors would replace that matrix with a charged vector buffer.
Neither variant is a proof of a complete source/ARG/result implementation.

The table includes one 512-byte vector and 4,096 bytes of result scratch. Current
scale metadata is recorded separately: 2M+512 bytes. These result-only totals do
not include that metadata, source/transform storage, digit-provider scratch,
queues, banking or simultaneous port demands.

| M windows | Existing scaled-FP32 six-plane control, B | Integer stream with future vector provider, B | Integer stream with implemented matrix provider, B |
|---|---:|---:|---:|
| 64 | 201,216 | 332,288 | 365,056 |
| 128 | 397,824 | 659,968 | 725,504 |
| 256 | 791,040 | 1,315,328 | 1,446,400 |
| 384 | 1,184,256 | 1,970,688 | 2,167,296 |
| 512 | 1,577,472 | 2,626,048 | 2,888,192 |

For a declared 2MiB result-only budget, the vector-provider formulas admit
408 windows for this integer collector versus 681 for the six-plane control.
These are conditional reservation limits, not usable complete-pipeline cohorts,
minimum-state bounds or target latency measurements. First-group aliasing,
recomputation, narrower cohorts or different loop orders could change the tradeoff;
none is assumed free or implemented by this result.

The practical lesson is to compare complete arithmetic and lifetime contracts.
Certifying four-byte integer intermediates does not automatically reduce an
already four-byte FP32 model, and fewer scale multiplications can cost extra
result residency and weight-context changes. Conversely, requiring exact mode
invariance everywhere can exclude a cheaper approximate route unnecessarily.
No physical energy or final-image benefit is claimed here.

## Evidence and reproduction

The [two-payload capsule](statistics/2026-12-07-compatible-integer-stream/README.md)
contains every group identity, panel state/work record, result profile and bounded
resource summary. The full replay at clean source `b9282e29` passes; 354 combined
tests and Ruff on all four new Python files pass. Initial tail/metadata/fingerprint
adapter test failures are retained and were corrected before the full replay.
All runs use 3GiB/no swap and live host-space guards, with zero OOM events.
There are no new model downloads or activation/output tensor archives.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python scripts/probe_compatible_integer_stream.py --parent results/compatible-integer-modes-packed-20261206/report.json --output results/compatible-integer-stream-replay
```

Restore the parent frozen inputs and pinned cached weights before replay.
Historical group fingerprints are wide-oracle fingerprints; compare integer
values in the same dtype before treating a different typed hash as a failure.
The tests also cover synthetic K/N tails, ordering, aliases, overflow and the
non-distributive FP32 scale example. Frozen local equality preserves the selected
approximate operator; it does not establish native BF16 or final decoder quality.
