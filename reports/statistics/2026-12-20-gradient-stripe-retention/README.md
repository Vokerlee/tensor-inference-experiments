# A static K-stripe placement matches the late-gradient hint

The [one-bit transfer](../2026-12-18-shared-activation-hint-transfer)
compares whole four-row groups retained exactly or encoded in INT8.
A common one-bit codebook saves 3,048 bytes of peak against its best
fixed layout in the recorded cohorts. This replay gives a fixed
compiler plan another choice. It can retain individual K256 feature
stripes while the early FC2 still consumes the original BF16 data.

## Search and controls

The matched ConvNeXt capture has 48 rows per cohort, 12 contiguous
four-row groups, 768 features and a learned 128-column FC2. Use the
same nine disjoint cohorts, two controlled losses, seven incoming
gradient supports and relative Frobenius tolerance 1/128. Early FC2
is exact in the declared integer-lattice reference. It completes its
reads before compression can destroy those inputs. The later
weight-gradient contraction takes the saved stripes. The replay
prices one original raw group on ingress, the out-of-place
destination while packing, and all later reads in 32-byte units.
Encoder and decoder each cost one 128-element-per-tick pass.
Retained and encoded stripes occupy 2,048 and 1,032 B respectively.
This is serialized activation service, with the early FC2 and late
GEMM computation common to the compared paths. It excludes
matrix scheduling, control issue overhead and actual banks.

For source matrix \(X\), reconstructed source \(\widehat X\) and
fixed incoming gradient \(G\), the measured difference is
\((\widehat X-X)^\mathsf{T}G\). The three feature stripes give
disjoint rows of this matrix, so their squared Frobenius errors
add exactly. Within each stripe the replay preserves cross-row
cancellation with an integer Gram calculation. It verifies
agreement with the full Gram for representative whole-row masks.

Enumerate every layout expressible by a subset of row groups
kept exact across all features and a subset of feature stripes
kept exact across all rows. There are 28,666 distinct menus.
The strongest whole-row static control exhausts all 4,096 row
masks, using the same stripe transfer prices. Its whole-group
temporary-copy accounting reproduces the earlier common 58,488 B
minimum. The published one-bit schedule retains the union of
both branches through group 10 and is repriced using the same
stripe transfers and early exact FC2 constraint. It may demote
unneeded raw stripes once the bit arrives. The protocol does not
charge for producing that bit. A separately computed single-query
oracle minimizes the number of exact stripes across independent
row masks for each feature stripe. It knows the later query and
uses a more general family than the static search.

## Results

| Policy covering both late receivers | Peak bytes | Serialized activation ticks | Exact stripes |
|---|---:|---:|---:|
| Best common whole-row static | 58,488 | 5,838 | 21 |
| Best common stripe static by capacity | 55,440 | 6,084 | 18 |
| Earlier one-bit policy at matched prices | 55,440 | 6,084 | 18 per branch |

The common stripe layout keeps the first feature stripe for all groups
and keeps both other stripes only for groups 2, 4 and 11. It covers both
losses and all seven requests in all nine recorded cohorts. Four-row
allocation can therefore make a hint appear essential to reach this
particular capacity point. Under the broader static menu, the same
point is attainable without a hint. This uses hindsight across the
capture. The minimum-capacity layout selected on the initial cohort
alone passes 80 of 112 held queries and the fastest layout selected
there passes 86. Both select the same placements as the corresponding
whole-row fits. The common stripe layout is a finite-sample capability
result, without a validated deployment rule.

The least-memory layout would change row 0, output channel 0 if
the early FC2 read the later INT8/BF16 reconstruction. That
ablation violates the exact early reader even though the same stored
representation meets the sampled late tolerances. It gives the
compiler a reason to place the conversion after the early read.
The single-query oracle needs at most five of 36 exact stripes in
every held cohort/loss case, which leaves headroom in a larger
action/information model. That oracle prefix may be undisclosed
and no physical schedule is claimed for its choices.

The matched stripe policy saves 3,048 B of peak with 246 additional
modeled ticks compared with the common whole-row control. Choosing
minimum time in the 58,584 B arena still selects whole rows. The
reported 5,838-tick control is 20 ticks above the old group-service
calculation because this replay rounds individual stripe transfers
including metadata. The 3,048-byte reduction applies to the
activation pool and cannot establish a full training peak or runtime.

## Reproduction

[Result](result.json) records fixed layouts, exact mismatch witnesses
and per-query oracle packet counts. [Hosted run 50560495646](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50560495646)
uses the inputs and scripts archived at
`snapshot/gradient-stripe-retention-20261220`.

```sh
PYTHONPATH=scripts python scripts/gradient_stripe_retention.py --output /tmp/gradient-stripe-retention.json
```
