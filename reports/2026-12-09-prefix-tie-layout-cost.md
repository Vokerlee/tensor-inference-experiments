# Ordered-prefix follow-up: charge the input-layout conversion

The [initial experiment](2026-12-09-prefix-tie-mask.md) supplied both row-major
and column-major inputs before timing. Its fastest control is therefore a
prepared-layout baseline. This follow-up starts competing practical paths from
the same row input and includes a tiled GPU transpose followed by exact
column-layout summation in every timed graph invocation.

The candidate is unchanged. The additional control uses a standard padded
32x32 shared-memory transpose; it is not proposed as a new algorithm.
The two cohorts and all 144 original trajectories are unchanged. Seven rotated
rounds compare six methods; no new model or activation capture is used.

| Cohort | Trajectories | Prefix, microseconds | Transpose + sum, microseconds | Prefix / best row-input control |
| --- | ---: | ---: | ---: | ---: |
| Frozen P/V | 144 | 3.8816 | 5.3024 | 1.761 |
| Frozen P/V | 1152 | 7.0425 | 5.8432 | 1.205 |
| Frozen P/V | 9216 | 34.8255 | 17.4432 | 1.997 |
| Constructed ties | 144 | 3.2576 | 4.6304 | 1.839 |
| Constructed ties | 1152 | 5.5064 | 5.8432 | 0.942 |
| Constructed ties | 9216 | 27.3907 | 17.4432 | 1.570 |

The best row-input control is warp-serial at 144 trajectories and transpose plus
sum at 1152/9216. Every frozen-data case still loses, by 20.5% or more. The
favorable synthetic 1152 case has a 5.8% lower median than the matched control;
this narrow result is retained, but is too small on an active desktop GPU and
too constructed to establish a useful neural-workload acceleration.

The verdict remains to park this acceleration path for the tested frozen
workload. It would have been too broad to claim that it loses for every possible
layout contract. The prepared-layout and row-input comparisons remain separate.
The initial and follow-up raw timings are both retained rather than replacing
one by the other. Input-layout conversion can be a substantial part of a fair
comparison even when all methods implement the same numerical recurrence.

All 126,144 new output words, 21,024 admission-mask words and 252 raw timing
samples pass producer-independent replay. The full transpose is timed; product
generation, host transfers and graph setup remain excluded for every method.
This is a prepared-product simulation primitive, not complete GEMM/network
latency or target-NPU energy. [Full evidence and both audits](statistics/2026-12-09-prefix-tie-mask/README.md)
reuse the exact original input capsule without duplicating its data.
