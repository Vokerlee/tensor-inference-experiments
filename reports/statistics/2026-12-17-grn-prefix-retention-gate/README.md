# Irrevocable activation retention through global response normalization

Global response normalization (GRN) uses spatial energies from the
entire input map. Quantizing one group of rows can change the gains that
will be applied to all rows, including those still held in BF16. This
replay asks whether a producer can commit each chunk to a format and
discard its raw copy while keeping a whole-map GRN error guarantee.

The inputs are the three complete 56 × 56 × 384 maps entering the
learned GRN operations in stage zero of ConvNeXt V2 Tiny. They come
from one captured image. Each starts from the same BF16-rounded source
used by the [signed-statistic replay](../2026-12-17-grn-signed-statistic-update).
The reference evaluates GRN in real arithmetic using the archived affine
parameters. The experiment bounds local error at the GRN output, before
FC2, under the stated real-arithmetic reference.

## Decision and certificate

Receive 98 chunks of 32 consecutive spatial rows. Each row has one
256-channel group and one 128-channel group. One covering power-of-two
scale per group is used for INT8 or INT4. Try INT8 alone, or try INT4
then INT8. When both trials fail, keep that chunk in its original
format. A successful decision must guarantee the error budget even if
the entire unread suffix stays in its original format. Each successive
commit reestablishes that invariant with its updated accumulated error.

For each channel, let `S` and `U` be the original spatial energy and
sum, `T` the signed energy change from the committed codes, and `R`
the energy of their encoding residual. Let `a` be the original GRN
gain, `a'` the gain with energy `S+T`, and `d=a'-a`. The channel's
squared GRN output error is

```text
a^2 R + d^2 (S+T) + a d (T+R).
```

This follows by expanding the error `a(q-x)+dq` for original values `x`
and decoded values `q`. The last term retains the sign of the interaction.
The modeled error budget is a fraction of the full reference Frobenius
norm. Rational upper and lower bounds audit each completed map. The
reported relative errors are evaluations of that norm ratio.

- **Prefix only, separate bounds.** Use a lower bound from the observed
  original rows for the reference. For frozen original gains, maximize
  the convex residual-energy quadratic over the simplex of possible
  normalized channel norms. For recomputed gains, bound the signed norm
  changes from the two observed prefix energies and propagate the
  shared mean interval.
- **Prefix only, joint bound.** For frozen gains, subtract the observed
  reference-anchor quadratic from the scaled residual-energy quadratic
  with the same unknown gain. Bound their gap over the simplex by
  relaxing its total-mass constraint with a nonnegative multiplier.
  A nonpositive bound suffices for admission.
- **Original full-map statistics.** Give the policy the original energy
  and sum per channel. Gain enclosures and the signed identity give the
  trial's complete error bound when all unread chunks stay in BF16.
  This control needs a prior producer summary or prepass. Its collection,
  storage and movement are outside the replay's byte ledger.

## Retention model

Each decision retains only the selected payload. The transient byte
count includes the previously committed payload, one raw incoming BF16
chunk and one INT8 trial. The latter accounts for eight bytes of scale
headers per row. BF16 itself has no such headers. The ledger does not
charge channel statistics, allocator padding, later decoding or
data-movement service. Its budget is 2 MiB. All-wide retention has
2,408,448 payload bytes and a peak of 2,420,992 with the trial.

## Results with plain BF16 fallback

The prefix policy with separate bounds admits zero chunks in all three
maps, at relative tolerances 1/16, 1/32 and 1/64. For frozen GRN at
1/16, coupling the error and the anchor certifies 13, 11 and 7 INT8
chunks. At 1/32 it certifies 3, 3 and 2. At 1/64 it certifies none.
Every joint-bound map still exceeds the 2 MiB budget. These are admission
counts of the tested sufficient conditions with unrestricted future
suffix, without a lower bound on what any causal policy can achieve.

With complete original statistics, applying the INT8-only menu and
recomputing GRN gains produces the following outcome. Entries are in
stage-zero block order.

| Relative tolerance | INT8 chunks out of 98 | Peak live bytes | Relative GRN error |
| --- | --- | --- | --- |
| 1/16 | 98, 98, 98 | 1,253,888 / 1,253,888 / 1,253,888 | 3.0932% / 3.1177% / 3.5931% |
| 1/32 | 98, 98, 73 | 1,253,888 / 1,253,888 / 1,542,656 | 3.0932% / 3.1177% / 3.1173% |
| 1/64 | 23, 24, 18 | 2,144,256 / 2,132,224 / 2,204,416 | 1.5537% / 1.5546% / 1.5395% |

At 1/16 the INT4-first menu raises block zero's peak from 1,253,888 to
1,909,248 bytes. The first three INT4 chunks consume enough of the
whole-map error budget that only 38 additional chunks reach INT8,
whereas the INT8-only menu commits all 98. Block one improves its peak
by 6,144 bytes with one INT4 chunk and 97 INT8 chunks. Lowering the
first accepted format can increase the final peak under a shared
error budget.

## Lossless fallback and a tighter budget control

The exponent32 BF16 layout from the [GRN storage study](../../../models/convnextv2-tiny)
stores each group of 32 values with their signs, mantissas and relative
exponents. Count actual exponent escapes and charge a separate terminal
offset per chunk. For a chunk with `n` values and `e` escapes, the count
is `3n/2 + 6n/32 + 4 + e` bytes. Each peak charges the previously
committed payload, one raw chunk and the larger of that chunk's
lossless encoding and its INT8 trial. This is a count for retention,
with no measured hardware encoder or decoder service.

| Policy | Peak live bytes in blocks 0 / 1 / 2 |
| --- | --- |
| Lossless BF16 only | 2,076,519 / 2,061,595 / 2,060,683 |
| Lossless fallback, prefix-only joint bound, frozen GRN at 1/32 | 2,051,005 / 2,036,889 / 2,044,215 |
| Lossless fallback, full original statistics, recomputed GRN at 1/64 | 1,884,716 / 1,863,268 / 1,912,420 |

Lossless alone fits all three maps under the modeled 2 MiB cap. Its
remaining headroom is 20,633 to 36,469 bytes before the excluded
costs. This removes the need to accept numerical loss merely to fit
these maps in the record budget. With the full original statistics,
using the same INT8 choices as before at 1/64 creates an additional
148,263 to 198,327 bytes of peak headroom versus lossless alone.

For frozen gains and an INT8-only menu, the certified costs add over
disjoint chunks. Use the complete original energy and sum, then
compare two allocations with plain BF16 fallback. The offline control
sorts by cost and maximizes the number of admitted equal-size chunks.
It audits that set's peak in the original chronological order. The
other policy reserves the full error budget in 29 equal shares and
accepts up to 29 chunks which fit an individual share. The count 29
comes from the all-wide resident size plus the full staging reserve.
Actual peaks can fit with fewer commits depending on where the wide
and compact chunks occur.

| Relative tolerance | Maximal count with sorted costs | Number of maps fitting 2 MiB | Count with equal reserve | Number of maps fitting 2 MiB |
| --- | --- | ---: | --- | ---: |
| 1/16 | 98, 98, 98 | 3 | 29, 29, 29 | 3 |
| 1/32 | 98, 98, 77 | 3 | 29, 29, 29 | 3 |
| 1/64 | 28, 28, 21 | 2 | 11, 8, 0 | 0 |

With sorted costs at 1/64, the first two peaks are 2,096,128 and
2,084,096 bytes. For block two, 21 commits leave 2,155,776 bytes of
payload even before staging. Under the frozen-gain additive certificate
and these two formats, changing the order cannot fit that block. The
lossless fallback fits it with no new activation rounding.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49938437182)
preserves 30 policies and six allocation outcomes per map, with 1,097
analytic controls in each process. The replay verifies candidate channel
energies and residuals using direct sums of squares and checks the final
error under a separate full-map certificate. The preserved runs share
the same inputs, and all overlapping policy decisions, peaks and error
values agree exactly across versions. The [archive index](index.json)
binds the runs, 19 source blobs, archived measurements and logs. Peak
host verification RSS was 60,368 KiB on the GitHub-hosted runner.
