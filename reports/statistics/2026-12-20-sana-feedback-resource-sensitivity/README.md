# Which resource makes narrower SANA feedback valuable?

The [Wan feedback comparison](../2026-12-20-wan-feedback-readout-bound/README.md)
was limited by a fixed last intake. This sensitivity check uses
the dense [SANA projection calendar](../2026-12-20-residual-k-service-calendar/README.md)
with larger simultaneous K-window state. It tests whether cheaper
feedback can change a static matrix order, the number of row
contexts retained, or completion at a fixed storage budget. The
counterfactual does not prescribe a numerical encoding or claim
that a 256-byte record can preserve the required result.

## Separate resources and controls

Use the archived 1,024-row projection with 2 MiB of arguments,
128 rows in the live matrix context, a two-stage RHS reservation
and rolling LHS prefetch. Compare all legal K-window and cohort
shapes in the prior inventory model, plus complete-K and
weight-stationary backing. Near-core FP32 stays wide. Test
2 MiB of result storage and a 1.5 MiB quota. The latter represents
a smaller arena or an arena shared with other live values.
The result port and RHS programming run at 256 B/tick, with
32 and 256 B/tick DMA as in the original calendar.

Charge five feedback cases: wide storage and service, half
storage alone, half transport alone, half storage and transport
together, and the same combined case with one conversion tick per
N128 feedback transfer. Feedback writes and reloads both pay
conversion. A narrow persisted slot remains at least as large as
the final BF16 row-panel. This comparison assumes those addresses
can be reused in the stated format without a second copy of the
cohort. It leaves bank layout and conversion feasibility open.

An exact control can use a larger logical cohort without
inventing a smaller FP32 format. Keep the first panel-row
contexts in result SRAM and spill the remainder to global
backing at each nonterminal K boundary. Order the final panel
writes with the local prefix first. Consumed local FP32 slots
can then hold both their BF16 outputs and the final values of
the spilled suffix. Reserve the larger of the live local FP32
state and the complete cohort's BF16 output, plus the original
vector scratch and one additional 512-byte transfer slot.
This assumes a statically addressable result arena. The
backed state uses distinct global addresses across the active
cohort and charges every write and read on the shared DMA.
Enumerate this family's bound and replay the leading choices
alongside the union of logical cohorts.

The ledger enumerates the feasible static families separately
under each quota and mode. For each family, retain the leading
serialized-work and lower-bound candidates and the applicable
frozen prior plan. Realize the union of those choices under each
mode that can fit them. Thus the raw baseline may use any of the
same orders it can fit. Each chosen layout receives the same
deterministic dispatch priorities. The lower bound over the full
inventory menu allows ideal overlap of the DMA, result, matrix
and vector resources. The audited schedules provide feasible times
for the selected subset. Compare these as separate evidence and
avoid treating the selected subset as an exhaustive timing optimum.

Verify the original calendars and all new movement and programming
inventories. Retain the matrix configuration when a singleton K
window visits several row subgroups with the same weights. This
implements the original ledger's one-program-per-cohort rule.
Check unchanged matrix issue counts, row completion and legal
resource ordering. Numerical effects, energy and device time are
outside this counterfactual.

## Completion and the first-row tradeoff

| Result quota | Raw local FP32 | Half storage | Half transport | Both free | Both with conversion |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 MiB, 32 B/tick DMA | 994,064 | 897,842 | 920,681 | 848,408 | 897,842 |
| 1.5 MiB, 32 B/tick DMA | 1,086,952 | 897,842 | 1,056,232 | 848,408 | 897,842 |
| 2 MiB, 256 B/tick DMA | 472,362 | 472,362 | 472,362 | 472,362 | 472,362 |
| 1.5 MiB, 256 B/tick DMA | 472,362 | 472,362 | 472,362 | 472,362 | 472,362 |

The table shows the best feasible schedules in each matched
local menu, excluding exact overflow for a separate comparison
below. With narrow DMA, the paid combined case recovers the
storage-only time. The one-tick conversion consumes the single
beat gained on each transfer, while the smaller footprint still
permits a 512-row cohort with eight K blocks per window. At
2 MiB the raw winner uses 384 rows and six K blocks. At 1.5 MiB
it uses 256 rows and four K blocks. Their RHS programming
inventory is identical, 54,263,808 B. The larger cohort instead
reduces global traffic, from 27,230,208 or 30,998,528 B to
21,954,560 B. It keeps the same 128-vector live matrix context.

The fastest narrow-DMA paid schedule completes its first full
row at 444,833 ticks. The corresponding raw winners reach
their first rows at 363,500 and 304,322 ticks. Complete K
provides an even earlier first-row witness at 248,329 ticks.
The comparison therefore changes with the downstream graph's
release requirement. Wide DMA selects the same complete-K
witness in every mode.

## Exact overflow at the cohort threshold

| Result quota | Best tested exact overflow, narrow DMA | Rows per cohort | Global FP32 feedback, B |
| ---: | ---: | ---: | ---: |
| 2 MiB | 986,865 ticks | 512 | 2,109,440 |
| 1.5 MiB | 1,036,883 ticks | 342 | 36,864 |

At 1.5 MiB, the exact 342-row, eight-K-block plan backs just
nine contexts in each full cohort. It needs three cohorts for
1,024 rows. The paired 341-row control keeps all FP32 state
local but needs four cohorts with the same K window, weight
reservation and staging. Its backing count is 33,259,520 B
and it finishes in 1,220,932 ticks. The overflow route lowers
backing to 27,267,072 B and finishes 184,049 ticks earlier.
It improves the strongest tested local-only raw schedule by
50,069 ticks. This change uses no approximation.

Paid narrowed storage still has the best tested full-layer
time at narrow DMA. The exact-overflow lower bounds are
752,000 ticks at 2 MiB and 807,872 at 1.5 MiB. Both lie below
the realized 897,842 ticks, so the results do not prove an
advantage over every feasible exact-overflow calendar. With
a first-row deadline of 400,000 ticks in the 1.5 MiB profile,
the best tested exact-overflow plan remains eligible at
358,314. The fastest narrowed plan misses that deadline.
These observations distinguish savings from storage density,
changes in cohort count, and the latency seen by an early
consumer.

## Reproduction

Run `python3 scripts/sana_feedback_resource_sensitivity.py --output /tmp/sana-feedback-resource-sensitivity.json`.
The [resource comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50576277006),
[exact-overflow replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50576469119)
and [cohort-boundary replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50576619195)
retain verification logs. The last run produced [result.json](result.json)
at `snapshot/sana-feedback-resource-sensitivity-20261220` and
reproduces the earlier cases.
