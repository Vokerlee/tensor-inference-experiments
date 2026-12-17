# Code visibility at a fixed observer sideband budget

This replay adds position-indexed prefixes of the finite activation
code to the [packet permutation observer](../2026-12-17-packet-permutation-orbit).
It repeats the 48 INT4, INT8, E2M1 and E4M3FN Wan cases for implicit
im2col and temporal Winograd, and the 96 INT4/INT8 ConvNeXt GEMM
rows. All source data, W8 weights, diagnostic vector readouts
and non-prefix observations are shared with that study. Above
the sign bit, a prefix reveals the highest bits of the unsigned
magnitude field. Both decoded zero values use the same numerical
zero code in this experiment.

For every budget the replay solves the scalar finite assignment
within the signature classes of each packet and observer group.
It then re-encodes and evaluates the two extremal permutations
at the nonlinear receiver. One crossing is a valid counterexample
to exact discrimination with the revealed observations. Absence
of crossings in this search gives no bound on arbitrary quantizer
cell values. An independent
[code-stable reflection](../2026-12-17-wan-coupled-cells)
probe tests changes outside the original tuple permutations.

## Different allocations at the same payload

The table shows temporal Winograd E4M3FN after RMSNorm and the
diagnostic temporal difference, with four balanced observer groups.
All six references pass the 1/8 relative error budget, and four
pass 1/16 with the original captured input. Counts are the number
of those rows with a failing permutation for one of the tested
extremal scalar readouts. Interval width is the median relative to
the same group layout without code visibility.

| Total tag bits per aligned position across four streams | Allocation | Scalar interval width | Crossings at 1/8 | Crossings at 1/16 |
| ---: | --- | ---: | ---: | ---: |
| 0 | No tag | 100% | 6 | 4 |
| 4 | One bit per stream | 62.7% | 5 | 4 |
| 8 | Two bits per stream | 53.8% | 5 | 4 |
| 8 | Weight-directed | 33.6% | 2 | 4 |
| 12 | Three bits per stream | 21.0% | 0 | 3 |
| 12 | Weight-directed | 11.6% | 0 | 2 |
| 16 | Four bits per stream | 8.3% | 0 | 1 |

The prepared allocation greedily minimizes the separable score
\(\sum_i s_i4^{-b_i}\), where \(s_i\) is the centered static
coefficient energy of stream \(i\) at the differential readout,
and \(b_i\) is its prefix width. Each extra bit removes a
decreasing amount from the score. This proves optimality for
the declared score, whose purpose is to propose an allocation.
It does not establish a globally optimal sensor for the discrete
codebook or a nonlinear readout. In the example at eight bits,
one plane receives zero bits because its map cancels at the
linear difference. The remaining planes usually receive one,
three and four bits. This concentration is learned-weight and
readout dependent. For implicit im2col E4M3FN the same budget
and weighting rule yields an interval of 66.2% and still finds
all five crossings at 1/8.

## Shared finite-credit service

Each modeled encoder slot presents 32 lanes from each of four
streams. At 32 B per slot, eight total bits per aligned position
consume 32 B per produced word group and require no extra slot.
Twelve total bits require 48 B per word group. Across the 72
word groups in the fixture, the final tag arrives at slot 108.
With 256 B FIFO credit, the last source word completes at slot
101, which is 29 source stalls versus the untagged calendar.
With 64 B credit it instead incurs 35 source stalls. Both cases
deliver the final tag at slot 108. A larger atomic payload
than the credit is infeasible in this declared transfer model.
The price does not use any accelerator measurements. It is
conditional on simultaneous encoder delivery, an atomic word
and consumption at the modeled port. The tags become available
after candidate encoding. A gate using them needs a separate
decision that can still be changed at that point.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50079605888)
checks 144 cases, 648 finite-credit traces and 4,096 exhaustive
small allocation comparisons. The first run failed at a missing
result key. The successful runs agree on their overlapping
decisions and reported results within binary64 tolerance. The
[index](index.json) binds both the frozen input objects and the
hosted logs. From the repository root with the pinned NumPy
dependency and SciPy 1.18.1, run
~~~
OPENBLAS_NUM_THREADS=1 python scripts/audit_code_observation_prefix.py \
    --output results/code-observation-prefix
~~~
