# Paid acquisition of fixed paired observations

The first-row acquisition rule fails on the retained cases: its unweighted
SANA issue-demand index is **1.05903**, against 1 for the reference. The best
of 20 prespecified sensitivities reaches 0.98878 before PE programming, setup,
vector work and traffic prices. This narrow opportunity disappears in the
reported programming scenarios below. This is a result about this observer
and these saved groups; it does not exclude other adaptive precision methods.

## Executed evidence and scope

[Hosted run 48848885463](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48848885463)
completed at source `22be6bcd3d69124820497471a51aec2a952a84c8`, tag
`snapshot/paid-pilot-observation-2026-12-11`. Fifteen tests passed without
warnings. The independent implementation replayed 81,920 acquisition/full-gate
events and 1,392,640 resource-counter values. The complete result capsule is
125,025 bytes; source hashes, all arrays, all configurations, manifests and
an exactly reconstructible run log are in the
[statistics directory](statistics/2026-12-11-paid-pilot-observation/).

No model, weight interval or inference was downloaded or executed. The inputs
are the previously audited exact-residual, native paired-observation and
paired-sampling capsules. They contain eight fixed groups, four candidates
per group and sixteen **old** random banks, not new Monte Carlo validation.
Two groups are ConvNeXt, six are SANA. The SANA original call has1024 rows,
but only one predeclared16-row group per call has saved numerical values.
The sampled rows are spread through the original call. A pilot uses the first
p rows **in that saved group's order**, not p contiguous original tokens.
No observed group is copied into the 63 unobserved groups.

The native-model projections and their allowances are inherited evidence.
The norm gate remains an FP64 diagnostic; actual served low/high kernels,
outward finite gate arithmetic, rare-risk probabilities, complete network
quality and physical energy are not validated here. The proposed low price
uses K256 versus BF16 K128 issue demand; it does not establish an existing
INT8 ISA or credit a change of weight storage to activation quantization.

## Algorithm and statistical boundary

The candidate, complete63-direction bank, risk allocation, error tolerance
and full quality gate are fixed before pilot observations. Let A denote that
full gate, B the pilot's decision to continue observing, and E/Y the measured
error/reference projections. A first-p-row pilot buys the rest only if its
reference energy is positive and

`||E_p||_F² <= a * epsilon² * (ell/c) * ||Y_p||_F²`.

Here epsilon is the relative output-error tolerance, ell/c are the already
established fixed-count calibration constants, p is the number of pilot rows,
and a controls acquisition aggressiveness. This rule is an acquisition
heuristic. It is not a quality certificate. The final low event is **A AND B**;
all other cases use the high path. Thus false admissions remain a subset of
the fixed A event under its assumptions. No independence of A and B is needed
for this marginal argument; it provides no conditional-risk guarantee given B.
It does not permit a probe-dependent candidate, count or bank change.

Primary: RNE,63 directions,5% tolerance, risk 0.002, equal risk split,
whole-call allocation when verified, p=1/a=1. Sensitivities use p1/2/4/8 and
a1/4,1/2,1,2,4 globally. Both allocation scopes, four tolerances and the three
finite stochastic controls remain in the capsule. Best sensitivity means
post-hoc comparison on these old controls, not an independently validated
replacement controller. The complete bank's preparation is paid after abort,
and pilot work is reused after continuation.

## Primary result

The price is normalized array issue demand, **not** chip latency or energy.

| Saved group | Full gate /16 | Pilot continuation /16 | Final low /16 | Paid pilot | Always observe |
|---|---:|---:|---:|---:|---:|
| Conv00 |0|0|0|1.00000|2.49219|
| Conv01 |16|0|0|1.00000|1.99219|
| SANA02 |16|9|9|0.92358|0.80548|
| SANA03 |0|0|0|1.07541|1.28375|
| SANA04 |0|3|0|1.11447|1.28375|
| SANA05 |16|0|0|1.07541|0.80548|
| SANA06 |0|0|0|1.07541|1.28375|
| SANA07 |3|8|3|1.08991|1.19407|

The portable geometry rule switches Conv observation off before preparation:
even perfect acceptance costs at least1.5 before preparation for its N192
shape. Its full original M is not known and is not invented. Always-observe
controls above are separate from the geometry-filtered control.

For SANA05 the first row rejects every old bank even though the full gate
accepts all sixteen. Two rows recover all sixteen for a=1. However, the common
two-row rule still pays for failed groups: its six-group unweighted index is
0.9887828980, a1.12% issue-only margin. The six-group mixture is a descriptive
summary of selected captures, not the distribution of calls in a full model.
Every primary stochastic candidate aborts after the pilot on the SANA groups,
paying1.07541 while serving the reference. They are retained controls.

## Why acquisition and mapping must be priced together

For one group, put h=2/ceil(N/128), lambda=ceil(K/256)/ceil(K/128), r=p/m,
and t=63/Mscope. Here m is the group row count, K/N are reduction/output
widths, and Mscope is the verified preparation-owning row count (the saved
cohort for unknown scope). The issue-demand identity is

`C = 1 + t + h[r + (1-r) 1_B] - (1-lambda) 1_(A AND B)`.

An aborted SANA first-row pilot still costs 1.07541: both preparation and the
pilot are sunk. A small subset of accepted banks is therefore insufficient
to establish profit. This accounting identity is elementary; it is not a
new statistical theorem or a novelty claim.

The weight-stationary specialization has one K-tile PE context. Completing
pilot rows through all K and then returning to remaining rows can require
another prepared-coefficient programming pass. Keeping coefficients in
argument SRAM does not remove argument-to-PE transfers.

Two schedules are retained: cohort-local pilot/rest passes, and invocation-
batched pilot rows from all groups followed by the remaining selected rows.
The batched schedule amortizes at most one extra prepared-bank pass over64
groups. The other 63 groups' continuation and main-format decisions are unknown,
so extra program/setup contributions remain lower/upper scenarios. A second
main-weight format pass is included in the mixed-format upper scenario.
Both formats stage the existing BF16 view of W8; no smaller-weight-format
traffic saving is credited. Baseline weights are reused across the entire
original call, not needlessly reloaded per group.

For the best post-hoc p=2/a=1 setting, the same six-group descriptive mixture gives:

| PE program price w | Extra setup price | Cohort-local index | Invocation-batched index |
|---:|---:|---:|---:|
|0|0|0.98878|0.98878|
|0.01|0|1.00160–1.00282|0.99019–0.99150|
|0.1|0|1.11692–1.12915|1.00282–1.01591|
|1|0|2.27020–2.39249|1.12918–1.26010|
|0|128|2.31749–2.44249|1.13259–1.26656|

w is the cost of a PE-program byte relative to one LHS issue byte; the setup
price is an explicit per-extra-tile-event cycle-equivalent sensitivity. These
are declared prices, not measured port rates. The user supplied256 LHS bytes
per cycle, not an RHS rate. Additional preparation setup and possible mixed
main-format setup are included; fewer low-K main setups are conservatively
not credited. Common baseline setup is not a chip timing calibration. These
indices do not report actual energy, frequency or latency ratios.

## Buffer and traffic witness

The K-tile-outer/group-inner loop order can stage each saved group while
retaining X/D/Q and outputs in general on-chip memory. For SANA:

- prepared BF16 bank:725,760 bytes, two digit planes and 63 directions;
- shared argument reservation:956,160 bytes for observation,
  1,601,280 bytes for the staged low path, both below 2MiB;
- whole-call observer result reservation:1,032,192 bytes, below 2MiB;
- conservative general reservation:31,252,096 bytes, below 64MiB, including
  source/D/Q, original W8 and a complete BF16 view, final outputs, bank copy,
  partial-result storage and metadata.

This proves the stated buffer-capacity/loop witness, not SRAM-bank-port or
cycle scheduling. Keep source/argument traffic, argument-to-PE programming,
256-byte LHS issues,128-FP32 returns, quantizer groups, residual formation,
norm work and coefficient metadata as distinct counters. One explicit staging
schedule materializes D/Q in general memory before separate observer reads;
its write/read costs are retained rather than assumed fused away. The capsule
contains these counters, not only favorable cost totals. Vector/norm/metadata
energy has not been assigned and is not silently claimed zero on hardware.

## Interpretation and reproducibility

This version's small favorable sensitivity does not justify tuning a
per-layer acquisition oracle or claiming an energy saving. It identifies
three concrete restrictions: an unrepresentative cheap pilot can discard
useful cases; aborted observation still owns preparation; row-first acquisition
can add coefficient programming despite adequate SRAM capacity. These are
useful constraints on an alternative observation schedule/query direction.
Classical event restriction and banking identities alone are not new work.

The source, input hashes, full controls and independent replay support a
repeatable comparison. Reproduce in the bounded hosted workflow with
`diagnostic=paid_pilot` and the immutable source SHA. The owning requirements
supply exact NumPy/test pins. No transient-weight cache argument is used.

Earlier runs48847985458 and 48848520384 also passed. The second eliminated
repeated decompression inside the independent loop and separated always-
observe from geometry-only controls; the final run additionally saved and
independently checked every sensitivity summary. No numerical guard was
weakened. Hosted producer/auditor times 1.33/3.75 s and peak RSS 74,120/82,460 KiB
are reproduction costs only; no local numerical job was launched.
