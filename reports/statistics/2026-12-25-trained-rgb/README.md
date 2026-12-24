# How much early data survives a trained decoder suffix?

[Prediction](../../../data/trained-rgb-20261225/README.md) ·
[Machine-readable witnesses](../../../data/trained-rgb-20261225/certificate.json) ·
[Independent audit](audit.json)

## Scope

Replace the designed coefficients in the
[late-group construction](../2026-12-25-late-group-replay/README.md)
with the four trained parameter arrays at the
[decoder trace revision](../2026-12-01-decoder-source-consumers/README.md).
The [frozen protocol](https://github.com/Vokerlee/tensor-inference-experiments/blob/c8ce72ba577a8dc1c8ac67e4f83eadd093795483/data/trained-rgb-20261225/README.md)
precedes the numerical result. The first implementation rejected a
dyadic product off its initial grid. The corrected calculation covers
the full BF16 product grid and charges FP32 underflow without changing
the prediction, inputs or arithmetic contract.

The early half is 512 by 1024 sites, each with 32 groups of four
BF16 channels. The suffix starts at the last GroupNorm and ends at the
three-channel convolution. The chosen values are legal inputs to these
operators. They are **not** a capture of a sample generated from a latent.
At the cut there is no later access to the early source. Count all
information already released or retained. Both storage and any early
computation can be arbitrary.

## Result

| Continuations and observation | Verified pairs | Lower bound in bits | Excludes 25,165,824 bits |
|---|---:|---:|---|
| BF16 after a depth-11 FP32 sum | 132 | 27,103,440 | Yes |
| BF16 after up to 1152 additions on a path | 117 | 25,539,780 | Yes |
| Opposite probes at fixed variance, depth 11 | 99 | 23,454,900 | Inconclusive |
| Clipped 8-bit RGB after BF16, depth 11 | 64 | 19,806,360 | Inconclusive |
| Other groups fixed to a zero suffix, depth 11 | 0 | 0 | Inconclusive |

The reference is 48 bits times **all** early sites. The primary
certificate has 20 groups allowing four independent local words and
12 allowing two. Each group uses 510 by 1022 variable sites. Its
two-row and two-column margin is on the leading sides of its own scan.
Thus 52 bits times 521220 sites must survive. The serial limit still
certifies 49 bits per variable site. Products of alphabet sizes are
rounded down to a power of two per site for a conservative comparison.
A failed bound is not a storage upper bound. In particular zero for
the fixed background means that these interval witnesses were too weak.

## Why these witnesses suffice

1. All early words have identical first and second moments. Changing
   a later group therefore changes normalization in a predictable way.
2. In a differing group choose its first differing site in the certified
   corner scan. The other eight locations of the receptive field in
   this group agree on both inputs.
3. Two continuations change just this group. In the ideal projection
   the difference between the two input responses changes by one tap
   contrast. The other groups cancel even when their inputs differ.
4. Choose the same background in both continuations. A path across
   mixtures in each other group bounds how close the midpoint of the
   first input's outputs can get to zero, reducing the BF16 bin width.
   The path is an existence proof. A running decoder never searches it.
5. The tap contrast exceeds the worst change consistent with matching
   rounded outputs in both continuations. Consequently a common stored
   state is impossible. Different input pairs may need different
   continuations. The one-group retrieval and parity cost of the
   predecessor do not follow from this result.

The group alphabet is ordered (+,−,+,−), (+,−,−,+), (−,+,+,−),
(−,+,−,+). The corner is the row-major tap index. Witnesses follow
the lexicographic pairs of retained word indices. Each entry contains
an integer margin, output channel and the two constant probe values.
The margin is scaled by 255² times 2²⁶⁶. The audit derives a positive
margin separately. Its reported gaps are conservative test margins,
not the observed deviation in a generated image.

## Reproduction and limits

Use Python 3.12.16 and the standard library from the repository root.

```sh
python3 -B scripts/check_trained_rgb.py --output result.json
python3 -B scripts/audit_trained_rgb.py --output audit.json
```

[Search](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51680691285)
and [verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51681073981)
use the archived revision, a 27816-byte header including its length,
and 14860 parameter bytes by HTTP range. Neither accepts a full response.
An existing pinned safetensors file can be supplied with `--local`.
The audit reads the stored certificate and checks parameter hashes.
It tests BF16 boundaries by exact comparisons with squared rationals,
uses a rational exponential series and repeated squaring instead of
Decimal, and reconstructs the necessary inequalities without a clique
search. The two programs share the range reader and data specification.

The normalization uses exact moments and affine operands before
BF16 rounding, followed by correctly rounded BF16 SiLU. These are
declared semantics, not an assertion about a particular GPU kernel.
The optional byte map clips to [−1, 1], rescales to [0, 255] and
rounds to nearest. A different interface, source rereads, earlier
statistics, new input restrictions or a different graph order require
a separate test. No timing or quality gain is inferred.
