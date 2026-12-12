# BF16 exactness counts tighten the source allowance, without an issue win

Counting which BF16 source values lie off the observer's fine grid reduces
the deterministic source-error allowance on every saved case. With the
existing cheap receiving bridge, both integer observer representations now
admit all sixteen banks in SANA group07; previously the exact and dither
representations admitted thirteen and ten. Groups03,04 and06 still admit
none at the primary contract. The fresh-row mean remains **1.141234** high
baseline issue units. This is a useful information refinement, not a
demonstrated energy optimization or a complete dissertation contribution.

## Executed and independently checked

[Run48907365919](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48907365919)
passed23 tests at`65351dc5719b00310e91a2909fdd4a148bc3a7c6`.
Independent exact-integer/rational replay checked:

- All65,026 normal BF16 words and signed zeros at three fixed grid exponents:
  195,078 exactness predicates.
- 4,352 normalized signed/midpoint rounding cases, including rejection of an
  incorrect odd-integer translation rule.
- All473,088 captured source values, their exact fine-grid errors and counts;
  78 block error enclosures.
- All4,096 old decisions, their scalar work and six preparation/resource
  scenarios; all reported six-case aggregate arrays are independently replayed.

[Complete evidence](statistics/2026-12-12-observer-source-exactness/) retains
the exact count/mask/exponent arrays, all new gates and costs, finite checks,
report/audit JSON and the byte-exact reconstructible hosted log. Capsule:
211,662 bytes, SHA-256
`517c21fe2bca5f09fa594fce54e5af3fef2faca58aed482007ae6e5e0ef1e483`.
Report SHA-256:
`9ff3d5b7fda4f6abd121b06f62dae83d064a4c01c49cc7279a717b0f3cb6b5be`.
Hash-bound parents preserve the original source tensors, observed products,
receiving norms, exact receiving-error controls and all original randomness.

No weights, model parameters, new signs, ranks or tolerances were downloaded
or generated. No local numerical job was run. On the bounded hosted CPU,
producer1.95s/62,872KiB RSS and auditor10.73s/66,640KiB are reproducibility
measurements, not accelerator timing. This run completed without a failed
numerical attempt. The finite predicate domain does not assert that every
extreme word/grid combination is supported by the native candidate quantizer;
normalized rounding identities use unbounded integers where necessary.

## Information used by the count

Let X be the BF16 matrix, Q its signed-A8 containing-power-of-two candidate,
Delta=2^e the per-row/K256 primary step, D=Q-X and delta=Delta/128 the
residual-observer step. Nearest-even rounding gives

`D8 = delta * RNE(D/delta)` and
`D-D8 = delta * RNE(X/delta) - X`.

The identity holds at ties because Q/delta=128q is an **even** integer.
General odd integer translation does not preserve midpoint parity. For a
normal BF16 value with raw exponent E and fraction f, its significand is
128+f. Put T=ctz(128+f). The source is exact on the fine grid precisely when
`E+T >= e+127`; signed zeros are handled separately. Subnormals, infinities
and NaNs are excluded, with unsupported arithmetic rejected rather than clipped.

For n[r,g] off-grid entries in row r and block g, set
`A[g] = sum_r n[r,g] * 2^(2*(e[r,g]-8))`.
The remaining source error is bounded by
`sum_g sqrt(A[g]) * ||W_g||F`.
Native positive FP32 scaling, upward sums, roots and prepared weight norms
enclose this expression. The controller takes the paid minimum of this bound
and its old deterministic bound; no new statistical union cost is incurred.
The conditional law required by each randomized observer is unchanged.

Trailing-zero predicates, fixed-point grid arguments and norm inequalities
are established techniques; this experiment does not claim their novelty.
It tests a particular paid statistic for the current numerical observer.
No extra runtime receiving GEMM is introduced.

## All saved cases

Allowances below bound an output error in absolute Frobenius norm; they are
not measured errors or percentages. Off-grid fractions concern source values.

| Group | Off-grid fraction | Old source allowance | Count allowance | New primary admissions, exact / dither |
|---|---:|---:|---:|---:|
|ConvNeXt00|0.068512|0.278939|0.092969|16 /16|
|ConvNeXt01|0.070384|0.270296|0.078459|16 /16|
|SANA02|0.213129|0.714057|0.421285|16 /16|
|SANA03|0.155382|2.809826|1.370697|0 /0|
|SANA04|0.233963|8.305231|4.644784|0 /0|
|SANA05|0.179036|0.460720|0.244880|16 /16|
|SANA06|0.154688|2.726505|1.316886|0 /0|
|SANA07|0.216515|4.409228|2.337158|16 /16|

The primary contract is the unchanged5% relative local discrepancy with
invocation-union risk allocation. Both receiving bridges now have the same
primary admission counts for both representations. Other budgets/risk scopes
also remain in the capsule. ConvNeXt controls are geometrically OFF and serve
HIGH despite diagnostic acceptance. No old acceptance is lost.

Each SANA capture is one actual16-row group of an M1024 invocation; the
remaining63 groups are not measured or copied. Preparation amortization is a
declared resource scenario. The always-A8 baseline still passes the saved
local5% comparison on all eight cases, at issue ratio12/23. No whole-network
quality advantage, native random-law validation or corpus-wide guarantee follows.

## Paid implementation scenarios

A proposed128-entry/3-bit trailing-zero ROM occupies384 bits. Per source
value the ledger pays extraction/bit operations, lookup, integer addition,
comparison and zero testing; it also pays128-lane popcounts, count writes,
step metadata, positive FP32 allowance arithmetic and the final minimum.
Counts0..256 require9 bits and are stored as uint16. Exponent sums require
9-bit/range handling; a real circuit's placement, ports and latency are unknown.

The standalone scenario adds2*m*K BF16-source bytes. A proposed quantizer-fused
scenario avoids that **extra read only**. Both retain identical charged
logic/metadata and **all** old residual-encoding work as a conservative first
comparison. No unimplemented source-code fusion or deleted reduction is credited.

Fresh-row mean HIGH/preparation fraction is0.561523 and LOW/observer fraction
0.579710, giving1.141234 total issues. The widened2-byte RHS programming
control adds175,872–228,864 bytes per group. These are explicit work/traffic
scenarios; actual RHS rate is unspecified. LHS256-byte transfers,128 FP32
returns, padded MAC slots, prepared work and logical randomness remain paid.

Charging all recorded scalar/bit primitives at one operation per lane on a
serialized128-lane controller gives3.048680 with result updates in the array
service, or2.094957 if result updates share the VPU and the baseline is enlarged
consistently. Neither is chip time: a dedicated ROM/popcount pipeline has a
different circuit and schedule, which this primitive-count scenario does not
measure. Equal issue prices are likewise not equal energy prices. Any energy
comparison needs an explicit nonoverlapping cost vector for both alternatives.

The64MiB general memory is on-chip; shared2MiB argument and2MiB result arenas
still need explicit buffer lifetimes and ports. No whole-stream fit is claimed.

## Interpretation

The source representation's exactness is useful information, but this count
alone does not remove refusals in groups03/04/06 or make the controller cheaper
in equal-price issue accounting. Full-source norms no longer change primary
admissions after this refinement. This does not prove that the two bridges
are equivalent at every budget, nor that better source bounds cannot help.

Retain the mechanism and negative cost evidence without fitting count bins,
thresholds, sign banks or power constants. Further work needs a different
information/cost mechanism, rather than repeating this fixed comparison.
