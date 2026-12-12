# Optional RNE changes the pairing limit, but leaves limited opportunity

A free selector between deterministic nearest rounding (RNE) and any permitted
packet-local pair law has a nonzero opportunity ceiling even when forcing a
pair law on every row is worse than RNE. On the unchanged saved inputs, the
family-level ceilings on relative expected squared-error reduction are
**1.044–1.693% for ConvNeXt and 4.174–12.799% for SANA**, depending on bit width.
These are optimistic upper bounds, **not achieved improvements**. A positive
ceiling neither constructs a matching nor proves a useful hardware policy.

## Executed evidence

[Run 48923100334](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48923100334)
passed five tests and independent complete replay of all 1,056 row/bit cases
at `9a5c36ae6f7bbba41e5224fdc53c554df3baeb5c`. There were no failed attempts.
The immutable [parent evidence](statistics/2026-12-12-pairing-class-floor/)
supplies the exact pair-class floors and enclosed RNE reference. This readout
needs no weights, new source inference, random draws or receiving products.
It does not rerun the parent's numerical certificates.

The action is chosen from the current input **before** independent pair coins.
The pair option retains the parent's fixed P256 scalar marginals and may use
any disjoint matching within each K256 packet. Singles are allowed. The RNE
option changes those marginals; therefore the earlier mandatory-SR aggregate
exclusion is not an exclusion of this optional policy. Matching, selection,
wiring and metadata costs are optimistically zero.

## Envelope and scope

For saved row t, write L_t for the exact pair-class error floor, a_t for the
exact squared norm of the observed ordered-FP64 RNE error product, and R_t
for the parent's squared rounding-error allowance. These refer to the same
exact-real linear operation with fixed W8, not the native chip's arithmetic.
With the same fixed epsilon=2^-20, enclose the true RNE squared error D_t by

    Dminus_t = max(0, (1-epsilon) a_t - (1/epsilon-1) R_t)
    Dplus_t  = (1+epsilon) a_t + (1+1/epsilon) R_t.

Young's inequality gives both endpoints. Since every permitted pair law has
expected error at least L_t, even the free selector has expected error at
least min(D_t,L_t), hence at least min(Dminus_t,L_t). For a collection at one
fixed family and bit width, define

    H = sum_t min(Dminus_t,L_t)
    G = sum_t max(0,Dplus_t-L_t).

The possible absolute error reduction is at most G. When the relevant
denominators are positive, its relative reduction is at most

    min(1, G / sum_t Dminus_t, 1-H / sum_t Dplus_t).

The implementation handles zero-reference cases explicitly. All deciding
quantities are exact rational values; displayed decimals are summaries.
No raw squared-error sums are pooled across unrelated networks. This is not
a cross-bit selector, task-quality guarantee or energy result.

The independent auditor does not import the new producer or envelope core.
It computes the lower endpoint in factored form and the hybrid floor by
subtracting positive differences, then checks every saved field, collection
and immutable parent identity. The tests include a feasible seven-coordinate
quantizer witness in which mandatory pairing loses but optional RNE/pair
selection wins. Thus the distinction is real, rather than a reporting detail.

## Complete family results

| Family | Bits | Rows | Mandatory pair-law aggregate excluded | Optional-policy relative-gain ceiling |
|---|---:|---:|---|---:|
| ConvNeXt | 4 | 256 | yes | 1.044% |
| ConvNeXt | 6 | 256 | yes | 1.693% |
| ConvNeXt | 8 | 256 | yes | 1.314% |
| SANA | 4 | 96 | yes | 5.796% |
| SANA | 6 | 96 | yes | 4.174% |
| SANA | 8 | 96 | unresolved | 12.799% |

The four saved SANA groups from blocks 0 and 14 have zero optional-policy
gain ceiling at all three precisions. Only block 27 leaves a nonzero ceiling
in the two saved steps: respectively 5.784/4.550/14.528% and
10.596/6.743/16.891% at bits 4/6/8. This does not imply that these ceilings
can be attained or that the selected groups represent an entire network.
The parent experiments found no expected-MSE win over RNE for the tested
fixed adjacent CoSR law in any of the same 1,056 cases.

## Research consequence and retained evidence

Do not treat mandatory-SR exclusion as universal rejection of input-aware
selection. Equally, do not treat a positive optional ceiling as an algorithm.
The modest ConvNeXt ceiling and zero ceilings in four SANA groups provide no
reason for another matching/seed/model sweep under this unchanged action
class. Larger dependent blocks, changed reconstruction or scalar marginals,
and different final-output objectives remain distinct questions.

The producer used 0.38s elapsed / 50,064KiB peak RSS; independent replay used
0.24s / 50,640KiB on the hosted CPU. These are execution-resource records,
not target-chip performance. No numerical work or model download ran locally.

[Complete evidence](statistics/2026-12-12-pairing-hybrid-envelope/) retains
all row envelopes, exact summaries, report, independent audit and a losslessly
reconstructible hosted log. Capsule: 122,474 bytes, SHA-256
`7c6b256eda8b8ddb19f5072a75df1bf7d2c05ed6a46f3149ec2728b5fce21e89`.
Report SHA-256:
`b94b4788421b7cd04500c3a3a71fee280eae61ef703f54cd0b8f196ead4582fb`.
