# Code-only alignment observer: small gain over exponent-only control

Combining a code-L1 norm bound with the format's known nonzero peak floor is
stronger than the first L1-only ablation. At an additional-alignment tolerance of
1/32 it reduces unweighted source vectors by7.44% against h6, versus6.28% for the
exponent-only control. A compact code-energy observer reaches13.46%, requiring
square/reduction taps. This is a source-only observer tradeoff; final-network
quality, physical service and energy remain unmeasured for these dynamic choices.

## Decision and scope

Each producer cell contains128 symmetric INT8 codes with one containing POT
exponent. A nonzero cell necessarily has a code magnitude of at least64. Store
the signed nine-bit exponent and four-bit floor-log of the sum of absolute codes,
with a ZERO sentinel. These13 logical bits fit one proposed16-bit header. This
is a replacement format; retaining an additional old header plane would cost
extra. Generating it requires absolute values, an adder reduction and leading-bit
logic, not a square or a source-rounding-error tap.

For an already encoded cell, Cauchy's inequality gives squared L2 norm at least
squared L1 norm divided by128. The known peak independently gives a lower bound
of4096 in code units; take the larger bound. The header's rounded-down logarithm
keeps this conservative. Existing nearest-even alignment-error bounds and
UINT64/Q32 directed scaling then select the smallest certified h0..h6. A
power-of-two tolerance permits a right-shift comparison without integer square
root or a receiving matrix product. These are standard inequalities and an
executable comparison, not a novelty claim.

The bound concerns **additional alignment relative to already quantized source**.
It excludes the first producer quantization, weight error, convolution error and
network propagation. Its tolerance cannot be compared directly with the earlier
[full-source certificate](2026-12-06-adaptive-headroom.md), which also budgets
initial quantization. It is not a network accuracy guarantee.

## Same-source controls

All modes use the same48 archived operators and4864 windows. Old hash-bound
digit-vector arrays are reused after exact h6 reconstruction checks. Counts omit
output-panel multiplicity; unavailable choices would be excluded from both
eligible counts, but every measured window obtains a certificate here.

| Observer | Reduction at1/16 | Reduction at1/32 | Reduction at1/64 |
|---|---:|---:|---:|
|L1-only ablation|10.37%|5.63%|1.06%|
|L1 plus known peak|14.02%|7.44%|2.29%|
|Exponent-only|12.60%|6.28%|1.65%|
|Code-energy logarithm|23.42%|13.46%|6.74%|
|Wide exact code energy|24.73%|15.85%|7.95%|

The initial valid L1 bound loses to the exponent-only control because it ignores
already available peak information. Combining complementary lower bounds needs
no added field. The combined bound dominates the same exponent-only norm bounds
in directed tests, although that does not prove a universal vector-count gain.

At1/32 the combined L1 mode's pooled actual alignment relative L2 is0.001153,
well below its0.03125 limit: considerable conservatism remains. The improvement
over the cheap exponent-only control is only1.16 percentage points of source
vectors. Additional L1 observation may therefore fail a paid physical comparison.
The energy-log control's larger reduction is a necessary comparator; cheaper
arithmetic by itself does not establish a useful system tradeoff.

The [complete-decoder fixed controls](2026-12-06-propagated-headroom.md) are a
separate evidence level. Their h1 result does not establish final quality for
this window-dependent policy. The next numerical gate is current-source dynamic
selection in complete forwards, with fixed h1/h6, exponent-only, energy-log and
raw-A8 controls. A sparse correction route and source-storage benefits still
need shared-memory/port costs; nothing here establishes an end-to-end benefit.

## Verification

Thirty affected tests pass, including exact-rational rounding-error checks,
finite-BF16 exponent extremes, invalid metadata, zero cells and complementary
bound controls. Two independent saved-evidence audits each check136192 bounds
and116736 choices, including actual alignment SSE, eligible vector counts and
source hashes against the executed immutable revisions. They do not reconstruct
source headers or perform a separate neural-network forward.

The [evidence capsule](statistics/2026-12-06-l1-alignment/README.md) retains both
executed revisions, weak cases, all per-window arrays and logs. The first screen
uses628584KiB RSS in a1000M/no-swap/two-CPU scope; no model/weights are loaded or
downloaded. CPU execution duration is diagnostic and unrelated to target cycles.
