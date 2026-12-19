# Input format and the next write to a result buffer

## Predictions fixed before execution

Cross the two matrix issue geometries with the two storage layouts from
[the prior static controls](../2026-12-19-last-read-static-controls/README.md).
Keep the FP32 return width and vector service unchanged. Use four rows of
four planes, eight tiles, and a reduction of 768 values per plane. A
K128 path issues six fragments per tile and K256 issues three. One
matrix issue per tick and no feeder gaps isolate issue geometry.
Separate named working and handoff slots should avoid overwrite stalls
in both formats. Alias the working and handoff addresses and expect the
dense K256 calendar to stall two ticks. The K128 calendar should stay
unchanged. Check that the aliasing delay disappears if the next plane
waits two ticks after the third row's closing sweep.

For the orthogonal numeric test, use two identical output columns and
the frozen source family in the E4M3 reference simulator. All-one
weights and 768 copies of 129/128 give a common output shift after
rounding to E4M3. A contrast should cancel it and a thresholded ReLU
should expose it. The prescribed absolute output tolerance is 1/4 for
both receiving graphs. With prepared operands and sufficient storage,
the narrow schedule should be preferable for the contrast and
inadmissible for the ReLU. These are constructed arithmetic and timing
controls. Three equal 256-value blocks form the numeric projection. The products
and every intermediate sum are exactly representable in FP32, so the
order of their merge is immaterial for this test. The tests isolate an
error mechanism and a service mechanism, then combine the restrictions
in a finite choice table. They supply no measured end-to-end speedup.

## Results

The timing model counts through final inverse consumer service. It excludes
return transport, normalization outside that service, feeding delays and
weight movement. All paths return 512 B per N128 FP32 vector. In the
timing table, the format labels specify the modeled issue geometry.

| Geometry | Separate handoff, 36 KiB | Aliased handoff, 28 KiB |
|---|---:|---:|
| BF16 K128 | 778 | 778 |
| E4M3 K256 | 394 | 396 |

Only the K256 alias schedule stalls, for two ticks. The explicit two-tick
gap removes the conflict and costs the same two ticks. Thus at 28 KiB
the faster producer still wins for an eligible result with prepared operands.
The benefit of aliasing in the K128 case is capacity. The smaller buffer
costs timing in the K256 case. At a 36 KiB budget one can optimize format
first against the separate-slot schedule and then pick placement to attain
the best tested time. At 28 KiB there is only one feasible placement in the
menu. This experiment provides no evidence that a joint search algorithm
is needed.

| K768 reduce and receive | BF16 | E4M3 |
|---|---:|---:|
| Each projection for 129/128 | 774 | 768 |
| Contrast between the two projections | 0 | 0 |
| ReLU applied after subtracting 771 | 3 | 0 |

At equal tolerance 1/4 the contrast accepts E4M3 and the thresholded
ReLU rejects it. The all-one source is exact through both paths and their
receivers. When adding a serial FP8 conversion cost at 28 KiB, the contrast
chooses FP8 at zero and at 192 ticks and BF16 at 400 ticks. The break-even
price is 382 ticks in this model and budget. These prices test sensitivity.
There is no implementation of conversion or bank contention in this
schedule.

Choose precision and residency using output requirements as well as
producer speed. The static receiver-dependent decision suffices for the
two frozen input cases when each is known early. With an unknown mixture of
the two cases, the ReLU can benefit from identifying whether E4M3 is safe.
The relevant follow-up is to compare observation and placement timing on
that mixture, with any retained exact source and its access paid for.

## Reproduction

Run `python3 scripts/compare_format_and_last_read.py` from the repository
root. [Hosted run 50535434160](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50535434160)
uses [source c813549b](https://github.com/Vokerlee/tensor-inference-experiments/tree/c813549b52524cd4c8fe6c5279190d0dcf853820).
[result.json](result.json) records the timings, eligibility calculations
and all scenarios.
