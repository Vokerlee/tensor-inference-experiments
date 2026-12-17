# What equal source moments preserve across two hardware convolution paths

The replay uses six captured source windows from three Wan decoder
convolutions and the same archived learned W8 filter bank as the
[matched normalized contrast](../2026-12-17-wan-normalized-contrast).
It compares implicit im2col and temporal Winograd at INT4, INT8,
E2M1 and E4M3FN. Each route encodes its four source streams once
and preserves the sharing of an encoded stream across branches.
The downstream vector operation is a diagnostic difference after
applying channelwise RMSNorm independently to the two outputs.

## Available observations and their price

Let the cut error be \(\sum_i A_i e_i\), where \(e_i\) is the rounding
residual of source stream \(i\) and \(A_i\) adds its signed maps to
the cut through all paths. For a pair of sources, replace the two
terms by \((A_i+A_j)(e_i+e_j)/2+(A_i-A_j)(e_i-e_j)/2\). The two residual
energies follow from the original marginal energies and one cross
product. Compiled spectral caps bound both contributions. Disjoint
observed pairs can be combined. If two maps coincide up to sign, an
adequately oriented residual sum or difference can vanish and the
other term has zero map. This algebra applies to each of the two
output maps and to their mean and difference before normalization.

The fixed acquisition picks one pair for each nontrivial map using
only prepared weight caps. The union contains three pairs in these
captures, costing 6,912 scalar products beyond the marginal norms.
The complete four-stream Gram costs 13,824 additional scalar products.
The numbers count products only. Each pair also needs reduction,
access to both operand streams and temporary state if their arrival
times differ. The source observations require no full output or
multiplication by learned weights. The final RMSNorm error bound
still uses the available candidate outputs. The run leaves finite
device arithmetic and observer timing unspecified.

| E4M3FN route | Median differential bound / actual with marginal energies | With three pairs | Full-Gram worst-case lower bound / actual |
| --- | ---: | ---: | ---: |
| Implicit im2col | 24.95 | 20.84 | 11.03 |
| Temporal Winograd | 22.42 | 19.43 | 10.09 |

The fixed pairs attain the same differential bounds as all pairs in
each of the 48 cases. The full Gram can still change individual
branch or mean bounds. The fixed-pair normalized
error bound shrinks by a median 12.6% on Winograd E4M3FN. None of
the 48 matched cases is certified at 1/8, 1/16, 1/32 or 1/64 by
these observations. The replay verifies all the original marginal
estimates and post-normalization errors against the frozen baseline.

## An orientation limit

Let \(G=E^{\mathsf T}E=FF^{\mathsf T}\) for the residual matrix \(E\)
and let \(B_v\) have columns \(A_i^{\mathsf T}v\) for a fixed scalar
readout \(v\). The exact largest absolute error for that readout
among residuals with the observed Gram is the nuclear norm
\(\|B_vF\|_*\). This follows by writing \(E=QF^{\mathsf T}\) with
orthonormal columns in \(Q\) and maximizing the trace by the
orthogonal alignment formula. The maximum over output coordinate
readouts gives the reported lower bound on any guaranteed cap for
the vector norm. That bound allows arbitrary residual orientations.
This section gives an information limit for the Gram-only model.

A stronger invariance result uses the actual packet layout. On the
ambient real residual space, the cut's squared error is determined
by packet Grams and packet sums exactly when all pairwise products
\(A_i^{\mathsf T}A_j\) commute with independent permutations within
packets. Each same-packet block must have constant diagonal and
constant off-diagonal entries. Each cross-packet block must be
entrywise constant. Necessity follows by isolating individual
streams and then pairs in the quadratic form. The stated block
structure expresses the quadratic form through the observed sums
and Grams, proving sufficiency.

## Matched finite permutations

The replay permutes the 256 source coordinates of each packet, using
the same permutation across its four temporal frames. The temporal
Winograd input transform is coordinatewise, so the permutation
commutes with it. Fixed packet boundaries and permutation-invariant
scale selection preserve the encoding: re-encoding produces the
exact permutation of the original finite values. This preserves the
joint histogram of source/residual tuples and all per-packet sums
and Grams. Decoded weights and their positions are held fixed.

The finite witness searches packetwise source sorts aligned with a
fixed, weight-selected output coordinate. In all 48 cases it increases
the pre-normalization differential error, by 3.01–7.38 times. The
following counts compare realized relative error for the normalized
contrast, with the corresponding reference recomputed for each input.

| Relative budget | Pass on captured input | Pass on the permuted input | Captured pass becomes a failure |
| --- | ---: | ---: | ---: |
| 1/8 | 23 | 1 | 22 |
| 1/16 | 10 | 0 | 10 |

For call 60 in temporal Winograd E4M3FN, the error is 5.712% on the
captured input and 24.603% on its same-statistics partner. One case is
sufficient to rule out exact early admission from these summaries alone
on the stated input class. The early observer could safely reject both,
and later input-dependent receiver information could separate them.
The permutations are constructed controls; the counts do not estimate
the prevalence of these errors in generated videos.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50073747845)
checks 48 matched cases and 123 controls, including explicit
orientations attaining scalar Procrustes extrema. Both hosted runs
agree on overlapping numbers within binary64 tolerance and have
identical decisions. The [archive index](index.json)
records all inputs and hosted attempts. From the repository root, use
the pinned NumPy dependency and run
`OPENBLAS_NUM_THREADS=1 python scripts/audit_wan_source_moments.py --output results/wan-source-moments`.
