# Lower observer precision loses after its error allowance

Replacing the BF16 error observer by one proposed INT8/K256 observation
panel reduces its array issue price, but the complete controller loses
admissions and needs **1.314736** times the high baseline's array issues
with fresh row preparation. The sealed two-visit column pool gives
**1.314354**. Programming at the declared price0.1 raises these to
**1.338951–1.343118** and **1.326341–1.330507**, respectively.

The unpaid exact-spectral diagnostic still costs **1.307900** issues in
the fresh-row scenario. Thus merely improving the prepared operator-norm
descriptor does not rescue this fixed combination. Park this implementation;
do not tune its old tolerances, banks or ranks to the outcome. The test changes
both observer representation and the source-norm bridge, so it does not
attribute the failure to INT8 alone or exclude other observation laws.

## Executed evidence

[Run48894602954](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48894602954)
completed successfully at source`7aa8d42778cd27205c5c50cfe2036ff582d197af`,
tag`snapshot/low-precision-observer-2026-12-12`. **19 tests passed**.
Independent replay checked1,379,736 observer/scalar words, including1,016,064
native Gram entries,384 exact pathwise observer-error enclosures and4,096
decisions. Cost arrays were independently reconstructed. Scalar gates were
replayed operation by operation; other primitive ledgers were summed and
cross-referenced, not completely independently rederived.

[Complete evidence](statistics/2026-12-12-low-precision-observer/) retains
all eight cases, sixteen old banks, four unchanged tolerances, two risk scopes,
four descriptor controls, six preparation scenarios and all unfavorable flags.
The3,417,758-byte capsule SHA-256 is
`11cab117dede009cd2bb070ea0ba5b1555c5258a00c32976bb43d1c06928afe9`.
Its report SHA-256 is
`e678851f53654ca59e789df2505d73ea4ec3e8302f66169fdc5ce86c7a012a54`.
The exact hosted log is reconstructible using the byte-only log archive and
this capsule. No failed numerical run preceded this successful source.

Only four immutable weight intervals totaling20,496,384 bytes were fetched
remotely. No new model execution, activation capture or sign bank was used.
No local numerical job, model or parameter download was performed. Hosted
producer45.24s and auditor28.97s are reproducibility information, not accelerator
performance or energy. Their peak RSS was346,032/271,660KiB.

## Arithmetic and decision being tested

The served HIGH and LOW outputs are unchanged authenticated arrays from
[the finite generic gate](2026-12-12-native-generic-gate.md). Both use the same
fixed W8 matrix W. The source X is BF16; Q is its same nearest A8/POT candidate.
The source residual is D=Q-X and the exact prepared observation coefficients
are V=WᵀR for63 sign directions R. X and Q are fixed before the current bank.

Encode D on a known grid Delta/128, where Delta is the primary A8 quantizer's
row/K256 step. The new signed codes are at most64 in magnitude; residual
encoding error is at most Delta/256. No new maximum-range scan is needed.
Quantize V to signed8 codes on one containing POT grid perK256. The executable
reference forms V8 and its remainder deltaV=V-V8, checking that the latter
is BF16-exact before claiming native BF16 Gram descriptors.

The observation is O8=fl(d8 V8), with exact INT32 K256 products, exact normal
POT scaling and ordered FP32 tile merges. A sufficient pathwise radius is

`rhoObs = ||D-d8||F_up * ||V8||2_up
        + ||D||F_up * ||deltaV||2_up + rhoNative8`.

The last term encloses native observation accumulation using quantizer-derived
residual bounds and prepared block Frobenius norms. Three available controls
use: Frobenius descriptors for both operators; Frobenius for V8 and native-Gram
Gershgorin for deltaV; or native-Gram Gershgorin for both. The middle control
was prespecified primary. Exact spectral norms are an unpaid numerical
diagnostic, not outward certificates or a selected practical policy.

Native Grams accumulate BF16 products in K128 FP32 tiles and merge those
tiles in order. Gershgorin row sums include outward native entry-rounding
allowances from prepared row norms. The auditor separately reconstructs
these words and checks upper descriptors against exact integer-lattice Grams.

The receiving-roundoff bridge uses primary-quantizer row maxima to bound
source/candidate block norms, replacing full X/Q norm reductions. The full
LOW output norm remains a paid reduction. The previous exact Chernoff tables,
relative Frobenius decision and both conditional iid-sign risk scopes are
unchanged. Lower observer precision does not get a weaker accuracy contract.
The sixteen retained PCG64 banks do not establish native RNG independence,
feedback-safe bank reuse or an operational failure probability.

## Admissions at5% and invocation-union risk

| Saved SANA group | Previous BF16 observer | Both Frobenius | Primary delta Gram | Both Grams | Unpaid spectral |
|---|---:|---:|---:|---:|---:|
|02|16|0|16|16|16|
|03|16|0|0|0|0|
|04|2|0|0|0|0|
|05|16|0|16|16|16|
|06|1|0|0|0|0|
|07|16|0|0|0|0|

All counts are out of sixteen old banks. No inaccurate certified admission
was observed in this retained finite test; that is not a distributional claim.
ConvNeXt controls are geometrically OFF before runtime observation and serve
HIGH, regardless of their diagnostic acceptance flags. The six SANA archives
each contain one real16-row group from an M1024 invocation; the other63 groups
are neither generated nor replicated. Their mean is not a full-call or
whole-network result.

Always-A8 remains the strong softer-contract control, with issue ratio12/23
and a passing frozen local5% comparison on all eight cases. This controller
does not beat that baseline on this corpus.

## Costs and physical scope

For H=ceil(K/128), J=ceil(K/256), P=ceil(N/128), the query issue price changes
from1/P to J/(H*P). At K2880,N1152 this is1/9 versus12/(23*9).
One native63-row Gram costs63/(1024*9) after actual invocation amortization.
M streams:63 rows are not padded to128. The physical array still returns128
FP32 scalars per row and uses full padded RHS programming.

All six existing preparation orientations/consumed-pool cases are retained,
including an unused tail bank. Quantizer work, residual encoding, static
norms/Grams and final scalar gates are charged in primitive ledgers. The
fresh-row serialized uniform128-lane scenario costs **2.261258** before
programming. This uniform-lane model is not measured timing, an implementation
lower bound or a proof against dedicated fused statistic hardware.

Encoding has explicit general-memory staging traffic. The reference's
simultaneous arrays are not a claim that all banks fit the shared2MiB argument
arena. The device has64MiB on-chip general memory and2MiB results; full buffer
lifetimes, ports, RNG, overlap, encoding control and a physical schedule remain
unvalidated. INT8K256 is proposed and does not follow from existing FP8 support.
No target-chip energy, final network quality or practical novelty is claimed.
