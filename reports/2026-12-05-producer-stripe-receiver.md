# Current producer stripes: a stronger FP32 control fits, with explicit costs

Keeping only the current K group locally lets FP32 input transforms fit the
same declared argument-memory budget as integer transforms. This removes a
capacity-only argument for an exclusive integer advantage. It trades general-
SRAM source reads and, with an early inverse, additional FP32 vector additions.
The current numerical gate passes; it is not an energy or full-network result.
All weak/strong controls and failures are in the
[evidence capsule](statistics/2026-12-05-producer-stripe-receiver/README.md).

## Same encoded source and matrix products

The source is quantized once into pixel groups of128 channels. Every K256 stripe
views those authoritative codes and scales; source quantization is not repeated
for each output panel. Integer reconciliation/normalization and the established
FP32-transform/exact-pack control are checked separately. Both produce identical
codes and exponents in all270 K/N stripe records of the48 frozen operators.
No offline activation calibration or extra receiving product selects a mode.

Every4320 integer and scaled FP32 coordinate leaf matches the earlier
[column replay](2026-12-05-winograd-column-lifetime.md), and every original
normalized-producer output is reproduced bit for bit. Existing signed-INT8 digit
products execute the wide activation code against prepared W8 weights; their
issued work remains unchanged. The FP64 dot assertions are offline validation,
not extra matrix work proposed for a hardware controller.

This frontend equivalence is conditional. Synthetic C1 input and C257 channel-
tail tests expose wide spatial exponent spread: working-grid reconciliation
can change source values, and the original floating transform may exceed the
exact codec domain. Unsupported/mismatched cases have explicit status. The
observed48-operator equivalence is not a theorem about arbitrary networks.

## Known inverse orders, explicit FP32 association

Three controls use the same coordinate products: sum K groups before the
inverse; apply the full inverse to each K group before summation; or consume
columns and add their vertical-inverse contributions directly into four spatial
output accumulators. The latter uses fixed additions/subtractions, with no
new matrix product. Inverse-before-channel-sum is already in
[Hattink2020](https://sld.cs.columbia.edu/pubs/hattink_hpec20.pdf) and the existing
integer/Winograd runtime; the scheduling principle is not claimed new.

For the current frozen captures:

| Local numerical statistic | Capture0 | Capture1 |
|---|---:|---:|
| Original pooled relative L2 | 0.01703646 | 0.01648160 |
| Column-scatter difference RMS from original encoded output | 2.4173e-6 | 2.4444e-6 |
| Difference norm / original quantization-error norm | 7.77e-7 | 8.84e-7 |

The maximum absolute change is9.1553e-5. Around1.78 million output values change
numerically across the two captures; small error does not mean bit identity.
The full-per-K inverse has a similarly small local change. Its error cross
terms have opposite signs between captures, so tiny SSE changes do not rank
these orders as an accuracy improvement. This is local operator evidence on
two existing sources, not fresh trajectories or semantic image quality.

## Finite memory and source-read tradeoff

A hypothetical8×8 cohort of4×4-output regions has a34×34 source halo and256
F2 windows. Let C=O=1024, K=256 and N=128, giving four K groups and eight output
panels. Argument/result budgets are each2MiB. Every buffer has a disjoint
64-byte-aligned address. Explicit reservations include source/header/range
storage, first-stage rows, a coefficient, one W8 bank and its steps, two ready
codec rows and4096 bytes of scratch. These source patches are hypothetical
adjacent geometry, not the sampled frozen patches' actual arrangement.

| Source schedule / transform words | Argument reservation B | Result reservation B | Logical source read B | FP32 inverse/accumulation vector additions |
|---|---:|---:|---:|---:|
| Retained, INT16 | 1898560 | 1839104 | 1202240 | 147456 |
| Retained, FP32 | 2553920; rejects | 1839104 | — | — |
| Stripe, original inverse, INT16 | 995392 | 1839104 | 38471680 | 147456 |
| Stripe, original inverse, FP32 | 1650752 | 1839104 | 38471680 | 147456 |
| Stripe, column scatter, INT16 | 995392 | 1576960 | 9617920 | 221184 |
| Stripe, column scatter, FP32 | 1650752 | 1576960 | 9617920 | 221184 |

Retained-source mode holds the entire encoded halo across output panels. The
original inverse order revisits K groups for each transform column, so source
stripes are loaded four times per panel. Early column scatter keeps a K stripe
through all columns and reloads the full source once per output panel: eight
times the retained-source read count here. Both stripe modes use the same512
weight-context events and17039360 logical weight/scale bytes. Context count is
not measured programming time or an unavoidable global optimum.

For G K groups, the declared inverse/accumulation graph needs16G+8 vector
additions per window/panel before moving the inverse, and28G−4 for the early
control. At G=4 this is72 versus108. More vector-ALU service can matter even
when additions are few relative to scalar MACs. The matrix interface still
returns128 FP32 lanes; a coordinate event represents post-digit reconstruction,
not one physical matrix instruction.

The ledger conservatively reserves14 result vector planes for the original
order and12 for column scatter. It does not claim minimum live state or price
routing/codec circuitry. Input-transform value reads/additions are logical
nonpadding work; zero-padding handling and cache sharing need physical service
checks. General-memory source retention, original fanout, source preparation,
normalization throughput and output retirement remain required.

## Verification and reproduction

The separate auditor imports neither the stripe adapter/digit splitter/scatter
collector nor the lifetime producer. It reconstructs full-grid products with
FP64 integer dots and a signed-coefficient FP32 inverse loop, checks every code/
scale/product/output fingerprint and saved per-region statistic, then verifies
buffer addresses, versions, exact dependency interfaces and coverage. It checks
35389440 integers,13565952 FP32 outputs,144 case statistics and127312 events.
All240 lifetime contracts are retained:190 feasible and50 capacity rejections.
Thirty-six affected tests pass, including old column controls, zero data,
K/N tails, domain failures, stale versions and dropped dependencies.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_producer_stripe_receiver.py \
  --producer results/producer-exact-winograd-v3-20261205/report.json \
  --columns results/winograd-column-lifetime-v2-20261205/report.json \
  --output results/producer-stripe-replay
.venv/bin/python scripts/audit_producer_stripe_receiver.py \
  --source results/producer-stripe-replay/report.json \
  --output results/producer-stripe-replay-audit
```

Restore the bound parent evidence and cached pinned decoder weights using the
earlier producer study. Source3baeccd4 is clean/public. Host RSS stays below
821MiB; no new model, source tensor or large output copy is downloaded/stored.
Serialized lifetime events establish a conditional buffer program, not bank
ports, DMA gathers, overlap, physical timing, area, energy or final-network
quality. In particular, raw BF16 source with post-transform A8 and transformed-
operand materialization in general SRAM remain required stronger comparisons.
