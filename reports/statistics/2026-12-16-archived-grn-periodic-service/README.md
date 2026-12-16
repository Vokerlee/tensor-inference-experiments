# Repeated observer service under finite source and result credits

This experiment repeats three archived activation cohorts from a single
ConvNeXt V2 GRN/FC2 block. The input values, admissible narrow rows and
selective query counts come from the earlier audited controls. Each
phase of a repeating three-cohort pattern can execute wide or run the
guided numerical observer and narrow the certified rows. Uniform eager
observation is a comparison control. The mixed schedule is selected
with the archived service offers supplied. That selection is offline
and says which fixed pattern can attain a rate in this workload model.

Ingress, observation, matrix service and return are four ordered
serial stages. Ingress charges 6,144 bytes per cohort. A raw credit is
reserved before ingress and held through matrix service. An output
credit reserves four 512-byte FP32 vectors before matrix service and
is freed after return. Matrix and return stages process a whole cohort
at a time. This model isolates overlap between cohorts and has no
within-cohort tail prefetch. The observer retains the same setup and
direction charges as the [single-cohort experiment](../2026-12-16-archived-grn-observer-service/README.md).
The resident controls omit a read timing charge. The separately rated
read control adds one; the shared-budget control assigns fixed rates
of 512 B/issue each to producer and observer reads. It neither borrows
unused service nor dynamically arbitrates bus bursts.

Each pattern has a weighted dependency graph with stages and phases as
vertices. An edge consumes source service and advances zero or more
periods. The largest ratio of service to advanced periods on a cycle
is the exact steady period cost for that fixed pattern. A critical
cycle proves the lower bound. Independently checked stage offsets give
a repeating schedule at the same rate. Separate finite replays compare
the first result and the drained completion after 3, 9 and 24 cohorts.

## Results

| Observer service | Best fixed pattern beats all-wide steady | Uniform guided beats all-wide steady |
| --- | ---: | ---: |
| Resident, 256 operation units per issue | 101/288 | 24/288 |
| Resident, 1,024 operation units per issue | 156/288 | 154/288 |
| Resident, 4,096 operation units per issue | 174/288 | 169/288 |
| Separate observer read service | 119/288 | 63/288 |
| Fixed split of shared service | 37/288 | 0/288 |

Over the full grid of 1,440 settings, choosing a fixed pattern lowers
the steady period in 587. Minimizing the first three-cohort drained
time gives a strictly slower steady period in 243 settings. All
patterns and baselines within a setting use the same buffer credits
and service rates.

For block 1 at tolerance 1/32, cap one and resident service of 256
operation units per issue, three raw credits and one result credit
yield steady periods of 384 ticks for all wide and 462 for uniform
guided. Running wide once and guided twice gives 320 ticks. Its first
three cohorts finish at 452 ticks versus 408 for all wide. Over 24
cohorts it finishes at 2,692 versus 3,096. Raising result credits from
one to two shifts the all-wide bottleneck to the matrix engine and
reduces its period to 288, faster than the mixed period with only one
credit. With both result credits, the best pattern invokes the
observer on only one cohort per period and reduces 288 to 256 ticks.

With a fixed split of 512 B/issue per side, block 1 at the same
tolerance and rank cap with four raw credits and one result credit
has steady periods 480 all wide, 645 uniform guided, and 430 for
the best mixed pattern. The best mixed sequence still takes 750 ticks
to drain the first three cohorts, versus 576 for all wide. This is a
case where buffered overlap helps sustained progress without helping
the earliest drained window.

The [hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49772754424)
checks 12,960 rate certificates and their finite schedules. The
[archive](index.json) contains the witnesses and declared service
profiles. The activation cohorts are a finite repeated archive from
one image. The results are exact for the ordered abstract servers and
stated lifetime credits. They neither measure hardware energy nor
establish a production policy for arbitrary inputs.
