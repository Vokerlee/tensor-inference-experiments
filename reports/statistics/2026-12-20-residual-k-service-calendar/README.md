# A shared-port calendar for three frozen SANA layouts

The [priced-transfer comparison](../2026-12-20-residual-k-span-feedback/README.md)
selected a 384-row, 12-K128-window layout for the 1024×2880×1152 SANA
projection with 128 near-core vectors, two staged RHS ranges and one
prefetch LHS K slice. We freeze that layout and the two strongest
alternatives from the same weighted comparison. The complete-K alternative
uses 128 rows and one pinned RHS panel. The weight-stationary alternative
uses 96 rows and two pinned RHS panels per N group, with global reassembly.
All have the same K order within each output panel. The existing
[BF16 residual replay](../2026-12-20-sana-residual-bank-last-read/README.md)
provides the arithmetic cut. This check begins with the recorded BF16
shapes and retains their FP32 accumulation and BF16 gate-and-add contract.
It schedules movement and service without performing tensor arithmetic.

## Timed dependency model

One shared DMA serves LHS, RHS, on-demand skip, backing output writes
and backed row reads. The same 256 B/tick port serves FP32 feedback and
the local BF16 output writes and reads. The array issues one 256 B LHS
vector per tick. Its weight programming uses the same matrix timeline,
one 32 KiB block at 256 B/tick. This model has one live matrix context,
with bounded staging for two RHS blocks or spans, a rolling LHS K-slice
prefetch and two vector staging slots. Stages cannot reuse memory until
the preceding reader has finished. The local BF16 output can use storage
already available in its result reservation. The next row cohort cannot
overwrite the region until its readers have completed. Skip ingress can
overlap the last matrix issue group through vector staging. The model
charges two ticks for the rounded gate product and residual addition
on each N128 result vector.

A row is complete after its panels have all been produced and the row
reader has consumed them. The modeled common boundary is the last full
row consumed, with the first full row tracked separately. The auditor
checks precedence, durations, exclusive port service, GEMM issue count,
every row's completion, and matches the archived backing, FP32 feedback
and programming byte counts. Ready tasks compete under three deterministic
priorities. The comparison uses the quickest valid calendar for each
layout. It does not claim optimal dispatch for these task graphs.

## Completion, in modeled ticks

| DMA B/tick | Layout | First full row on quickest calendar | Last full row |
|---:|---|---:|---:|
| 32 | K windows | 392,068 | 1,117,890 |
| 32 | Complete K | 248,329 | 1,839,651 |
| 32 | Weight stationary and row reassembly | 1,550,400 | 1,791,224 |
| 256 | K windows | 193,540 | 541,058 |
| 256 | Complete K | 60,556 | 472,362 |
| 256 | Weight stationary and row reassembly | 593,517 | 669,997 |

The narrower interface provides a completion advantage in this model.
The windowed schedule is 37.6% shorter than the best realized alternative.
Even the prior optimum lower bound on transfer service across the two
alternative families is 1,375,232 ticks at the same rates, leaving
18.7% relative margin. That bound allows ideal overlap and excludes
array issues and vector work. It applies within the previously searched
families. The first complete row still arrives later with windows than
with complete K. This matters when a dependent stream can start before
the layer finishes.

The wider interface reverses the order. The complete-K calendar at
472,362 ticks precedes the 496,638-tick critical-path lower bound
of the frozen windowed graph. The additional FP32 return at K-window
boundaries contributes to the difference. Timed resource and lifetime
constraints, the consumer's first-row versus whole-layer deadline and
the relative bandwidth determine whether the backed-byte saving matters.

## Reproduction and limits

[Hosted run 50545484461](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50545484461)
preserves [result.json](result.json) with task counts, completed-row
boundaries, per-port service and deterministic calendar digests.

```sh
python scripts/residual_k_service_calendar.py \
    --parent reports/statistics/2026-12-20-residual-k-span-feedback/result.json \
    --output results/residual-k-service-calendar
```

These are modeled ticks at declared rates. They omit device calibration,
layer-to-layer overlap, physical bank mapping and command startup.
The output contracts cover this projection and residual cut. A different
reader, a second live matrix context or a separate DMA channel changes
its timing graph.
