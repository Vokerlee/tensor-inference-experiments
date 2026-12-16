# Timed precision-mask synthesis for convolution cohorts

The search reuses the [audited receiver-specific convolution model](../2026-12-16-conv-receiver-schedule/README.md)
and its numerical prefix bounds. A candidate is one admissible
prefix length per tile in a repeating four-tile pattern. Each tile
can choose a different length. Every admitted packet then runs in
the established physical issue order. Charged selection pays the
same observer cost as the prior timing experiment. The
realized-error controls use an offline quality oracle. The search
does not assume that a realized error stays below tolerance when
a prefix is shortened.

## Bound used for synthesis

The retained local chain starts at the preceding tile's last
matrix completion, and preserves dependencies that run through
the current tile's internal converter credits, forward tokens
and matrix events. The duration to the current tile's last matrix
completion is a valid lower bound, even if raw acquisition and
all other unavailable predecessors are allowed arbitrarily early.
These duration bounds add over the input pattern.

A suffix table minimizes that sum separately at each attainable
remaining count of narrow packets. This gives a bound for an
unassigned suffix when combined with the matrix, converter, and
shared-link work floors at the same total count. Branches whose
bound reaches an already witnessed period need no simulation.
The search evaluates at most 22 complete patterns per setting,
seeding with the wide, maximum-prefix and several low-bound
patterns. For each tested pattern a whole-event-graph cycle bound
and a verified lending schedule enclose its period.

The remaining subtrees are recorded explicitly. The independent
audit checks the local chain against the retained event paths,
recreates all eligible actions, verifies the subtree bounds and
checks that the subtrees and tested patterns cover the complete
prefix product. The reported final interval brackets the optimum
within this family under the declared resource model.

## Results

All periods are ticks per four tiles, with 10,240 bytes of modeled
matrix result storage and the FFFFR calendar. Wide in the table
means zero narrow packets in the evaluated policy. Charged settings
therefore retain the observer cost in this control.

| Workload, path and receiver | Selection | Eligible patterns | Evaluated | Maximum-prefix period | Search interval |
| --- | --- | ---: | ---: | ---: | ---: |
| SANA/4 positive, direct, contrast, slow converter | Charged | 144 | 5 | 1,124–1,125 | 1,124–1,125 |
| SANA/4 positive, direct, contrast, slow converter | Realized | 1,874,161 | 22 | 1,152 | 1,020–1,025 |
| SANA/4 positive, direct, ReLU, slow converter | Charged | 1,874,161 | 22 | 1,152 | 1,020–1,025 |
| SANA/4 positive, external, contrast, fast converter | Charged | 16 | 16 | 540–552 | 540–552 |
| SANA/4 positive, external, contrast, fast converter | Realized | 83,521 | 22 | 416–460 | 390–460 |
| SANA/4 positive, external, ReLU, fast converter | Charged | 43,520 | 22 | 436–470 | 408–470 |
| LTX-128/9 signed, local, ReLU, slow converter | Charged | 1 | 1 | 576 | 576 |
| LTX-128/9 signed, local, contrast, fast converter | Realized | 26,520 | 22 | 458–460 | 416–460 |

For both large SANA/4 direct searches, the four chosen prefix
lengths are 22, 23, 19, and 18, narrowing 82 of 144 packets.
The full narrow pattern takes 1,152 ticks; the shorter pattern
has a verified 1,025-tick schedule and every eligible pattern
has a lower bound of at least 1,020. The direct contrast
certificate leaves only 144 patterns, and the 1,124 lower bound
holds throughout that restricted family. Optimizing the certified
contrast masks therefore cannot by itself recover the gap to the
offline quality oracle under this hardware model.

For external-inverse Winograd the search strengthens bounds
against the space of admissible prefixes without finding a faster
attainable period than the maximal-prefix control in these
settings. For charged external contrast, all 16 candidates are
evaluated and no repeating schedule faster than 552 is witnessed.
The relaxed optimum may still be as low as 540. A different
prefix family, receiver certificate, resource model or arbiter
calls for a separate synthesis problem.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49806209113)
checks all eight settings, numerical eligibility, branch coverage,
cycle witnesses and repeating lending schedules. The
[archive index](index.json) binds the input and source hashes.
The experiment uses a diagnostic receiver with supplied reference
context for ReLU, conditional quantization and abstract timing.
There are no measured accelerator cycles, energy, or model-task
accuracy claims.
