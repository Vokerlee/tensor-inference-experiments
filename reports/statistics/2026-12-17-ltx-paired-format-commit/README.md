# Paired formats with a timed contrast decision

This replay applies a second, explicit format conversion to the FP32
values already emitted by the archived INT8 im2col and Winograd
convolutions. It uses 105 LTX-Video regions per route and 16 disjoint
horizontal or temporal site pairs per region. The baseline for each
conversion is its original incoming FP32 pair. Both original and
decoded lanes are available during this conversion, with no reference
convolution in the decision. The diagnostic consumer is the difference
of two RMSNorm outputs. Its error budget applies to this added
conversion, with the original upstream rounding retained in the input.

## Independent sites and paired coordinates

The site representation encodes each activation vector separately.
The paired representation encodes the midpoint and half-difference with
separate power-of-two scales, then reconstructs the two sites. Each uses
two equal-width code packets with one scale per packet. The code choices
are signed INT4, INT6, INT8 and E4M3FN. These are storage and conversion
formats in this study. They do not presume native support in the
accelerator's matrix instruction set.

For each action the reference is the same normalized wide contrast.
The norms of the two individual normalization errors give a lower and
upper bound on the joint error by the reverse triangle and triangle
inequalities. If the threshold is between these bounds, one mixed dot
product resolves the remaining sign-sensitive contribution. Single-site
conversion is available for independent packets. Midpoint encoding
commits or rejects a pair as a unit. The replay checks against literal
RMSNorm at the given original and reconstructed values.

The following counts are pairs out of 1,680 with both sites compressed,
before applying deadlines or a storage limit. The sitewise columns do
not include decisions to compress just one side.

| Format and receiving contrast | Relative RMS budget | im2col sitewise | im2col midpoint | Winograd sitewise | Winograd midpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT4 horizontal | 1/8 | 0 | 1 | 0 | 1 |
| INT6 horizontal | 1/16 | 0 | 646 | 0 | 659 |
| INT8 horizontal | 1/64 | 0 | 707 | 0 | 694 |
| INT8 temporal | 1/64 | 0 | 582 | 0 | 588 |
| E4M3FN horizontal | 1/16 | 395 | 1,539 | 389 | 1,541 |

With independent E4M3FN packets at the horizontal cut and 1/16, there
are 322 im2col pairs and 339 Winograd pairs where either individual
conversion passes and converting both fails. There are also six im2col
pairs and one Winograd pair where both must be converted to pass.

## Do the signed observations arrive in time?

The replay declares a site-major source with 128 FP32 words per source
tick and starts decisions when both sites are present. It reserves a wide
pair and two narrow packets until commitment. Pair alignment before
that instant is outside this reservation. A serial FIFO observer shares
the declared arithmetic and local-link budget. It commits before the
consumer deadline or emits the known safe format. The parallel option
computes ten Gram moments in one scan. The conditional option starts
with seven moments and revisits both sites only if the mixed term can
change the decision and the second phase fits before the deadline. The
midpoint path charges a preparation read to determine the two scales,
and the basis changes during preparation, conversion and reconstruction.
A four-byte scale is charged for each retained code packet.

For horizontal INT8 at 1/64, with midpoint coding, 2 MiB reservation
capacity, 2,048 arithmetic operations per tick, a 512 B/tick local link
and 16 output-panel ticks of decision slack, the replay commits:

| Observer | im2col sites | Winograd sites |
| --- | ---: | ---: |
| Parallel | 572 | 556 |
| Conditional | 92 | 84 |
| Without the mixed observation | 0 | 0 |

The im2col parallel observer avoids 363,280 bytes at the consumer
boundary and moves 4,153,000 bytes in its own local preparation and
conversion ledger. With equal price per byte this ledger has no
traffic payback. If all its bytes are incremental, boundary bytes
would have to cost more than 11.4 times the local byte price to offset
that traffic alone, before pricing arithmetic or producer buffering.
The values are outcomes of the declared service model. They do not
measure NPU time, energy, or accuracy on whole-network tasks.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50123454819)
checks 510 controls with the final formats. It covers both coupled
acceptance directions, format rounding, wide fallback and missed
optional phases. The three snapshots agree on 112 overlapping groups.
The [index](index.json) binds the source, complete logs and final report.
