# Finite endpoint quantizers: complete small receiver-order verification

The first frozen hosted run passed all 264 policy/precision/context/receiver
cases. An independent checker covered every admitted source through exact
finite code-cell endpoints, rather than sampling input vectors. All source
words, cell minima and witnesses are retained.

- [Hosted run 49562377005](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49562377005), job152605317292, attempt1, success.
- Executed source: `ace3e5d699fbd3ed7077fb1e0690dcced5d3c002`.
- Immutable source tag: `snapshot/endpoint-tie-order-20261215`.
- [Complete evidence index](statistics/2026-12-15-endpoint-tie-order/index.json),
  [archive](statistics/2026-12-15-endpoint-tie-order/evidence.zip) and
  [original hosted log](statistics/2026-12-15-endpoint-tie-order/hosted.log).
- Protocol SHA256: `27f745d1147bb9039e40b9258358379a6fa5328cb3570843d29806a8d306743f`.

## Compared contracts

The range header is1.5. The coarse codebook is `{0,1.5}` and the fine book is
`{0,0.5,1,1.5}`. Every reconstructed value is exactly BF16. RNE selects an
even integer code at ties. COHERENT instead selects1.5 at the upper fine
tie1.25; the lower tie0.25 already selects the coarse endpoint0. Other choices
are unchanged. This is a declared exact codec; approximate native division,
FTZ and other arithmetic graphs are outside the comparison.

Source precisions4–8 test both policies. Precision3 tests COHERENT only;
the corresponding RNE classification was not asserted. Source words are the
nonnegative BF16 range through1.5 with lower mantissa bits cleared for the
chosen precision. ACTUAL requires a source coordinate to attain the header.
BOUND treats it only as an upper limit. Each case uses one of12 fixed small
receivers, including null columns, one-/two-/three-input cases, small coupling
and exact class-boundary controls. Errors are real receiving squared errors
of finite native operands, with exact integer/rational computation.

## Complete result

| Recorded obligation | Hosted result |
|---|---:|
| Scalar source/code records across policies and precisions |63,761|
| Exact scalar code cells |55|
| Complete receiver cases |264|
| Cell minima with source witnesses |20,636|
| Cases preserving the compared order for all admitted inputs |135|
| Cases with an admitted order reversal |129|
| Proposed-class disagreements |0|
| Actual corrupted-evidence controls rejected |8|

The safe/unsafe split describes this deliberately constructed corpus. It is
not a frequency estimate for neural activations, a quality-improvement rate
or evidence of energy savings.

Selected BF16 records show why the contract details matter:

| Receiver | Context | RNE | COHERENT |
|---|---|---|---|
|`epsilon3`|ACTUAL and BOUND|Order reversal exists|Order holds for all admitted sources|
|`threshold_minus3`|ACTUAL and BOUND|Order reversal exists|Order reversal exists|
|`threshold_equal3`|ACTUAL and BOUND|Order reversal exists|Order holds for all admitted sources|
|`threshold_plus3`|ACTUAL and BOUND|Order reversal exists|Order holds for all admitted sources|
|`ones2`|ACTUAL|Order holds for all admitted sources|Order holds for all admitted sources|
|`ones2`|BOUND|Order reversal exists|Order reversal exists|

These are direct readings of stored case records, not additional local
numerical experiments. The result distinguishes tie ownership and an attained
maximum from nominal bit counts and an unnamed range parameter.

## Independent coverage

The producer uses integer quotient rounding and a Gram-based affine cell
minimum. The auditor imports no candidate numerical module. It independently
searches the finite reconstruction books, rebuilds every scalar cell and
derives its minimizing endpoints from receiving-vector coefficients.
For fixed reconstruction codes, the difference between the two receiving
squared errors is affine in the source; the common quadratic source term
cancels. Its endpoint minimum therefore covers the entire finite cell.
ACTUAL enumerates each possible maximum anchor, covering multiple maxima too.
Every reported minimum is checked through direct receiving dot products.

The eight controls modify a scalar record, a nearest code, tie ownership, a
cell endpoint, case coverage, a receiver coefficient, a safety result and a
minimum. Each damaged payload was actually passed to the independent auditor
and rejected. Complete rejection records remain in `controls.json` in the ZIP.

## Preservation and reproduction

The413406byte ZIP has SHA256
`3fddfd7d7786fa4e57d914c951ec53b0e05bd8bdf3b348285e246e9d111f7ba2`.
It contains all seven outputs: metadata, scalar words/cells, cases, every
cell minimum, report, independent audit and controls. The index binds all
executed source files and the original full log. Outputs remain archived
without an extra unpacked copy.

Use the immutable source tag and Python3.12.16 with the standard library only:

```sh
PYTHONPATH=scripts python3 scripts/probe_endpoint_tie_order.py \
  --output results/endpoint-tie-order \
  --protocol-sha256 27f745d1147bb9039e40b9258358379a6fa5328cb3570843d29806a8d306743f
PYTHONPATH=scripts python3 scripts/audit_endpoint_tie_order.py \
  --directory results/endpoint-tie-order \
  --protocol-sha256 27f745d1147bb9039e40b9258358379a6fa5328cb3570843d29806a8d306743f
PYTHONPATH=scripts python3 scripts/check_endpoint_tie_order.py \
  --directory results/endpoint-tie-order \
  --protocol-sha256 27f745d1147bb9039e40b9258358379a6fa5328cb3570843d29806a8d306743f
```

The hosted producer took0.65s/35544KiB, the independent audit0.82s/42408KiB,
and the corruption phase2.45s/64700KiB according to the original job log.
These are verifier-host measurements, never accelerator time or energy.

## Limits

Complete finite input coverage applies only to the listed small receiver
matrices and declared codecs. It is not exhaustive coverage of every receiver,
a proof for arbitrary dimensions, a full-network test or a universal FP32
accumulation guarantee. General mathematical classifications still require
proof and primary-literature comparison. No source carrier, ISA, matmul
kernel or model execution was changed. A tie-policy result alone does not
remove a wide receiver's rank obstruction or establish a useful hardware
optimization. No local numerical replay was used to prepare this report.
