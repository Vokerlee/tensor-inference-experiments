# Does an attention reader set naturally arrive in time to release V?

The [LTX disclosure experiment](../2026-12-20-ltx-disclosed-reader-frontier/README.md)
saves local storage if an exact reader set is announced while the
producer is still publishing. The announcement there is a fixture.
This check looks for reader selection arising from an existing
operator on captured inputs. It uses all 144 DINOv3 head cases
in the [probability/value archive](../2026-12-04-attention-mass-transfer/README.md).
Each case contains four query rows. The two resolutions reuse one
image. The capture callback excludes explicit attention masks,
causal masks and dropout. Its P and V are FP32. Every panel
is priced at four bytes per value in this replay.

## Two receiver contracts

For ordinary dense attention, a value panel is needed whenever
any of the four observed query rows has a nonzero FP32 probability
in that panel. Check that omitting all-zero contributions
reproduces the dense dot product on the exact dyadic lattice of
the archive. The simulation makes no assertion about the
unrecorded queries or the rounding order of a fused hardware kernel.

As a separate operator, keep the exact 16 or 64 largest recorded
probabilities in each query and divide the weighted sum by their
selected mass. Ties use lower key indices. Updating the four heaps
is required for this operator. A previously observed key that has
fallen out of a prefix heap cannot enter again, since later keys
can only raise that heap's cutoff. Verify the final indices
against full sorting and recompute each output from only the
panels still resident. Compare the resulting sparse operator
with the normalized dense product to quantify the change in
receiver quality.

## Controls and resource prices

Retain K128 panels of 64-channel V, with a shorter final panel
where appropriate. One control retains all V until the terminal
support is known. The panel policy retains all eligible V needed
by any observed query, and may release a panel after no active
reader remains. For dense P/V a panel can retire from the retention
store if it has no nonzero contributor. The separate eager static
control instead consumes each completed P/V panel in order and
retires its V immediately, keeping four 64-element FP32 result
vectors. That eager comparison prices source intake and P service
and grants zero matrix-service time. It is an optimistic lower
bound rather than a measured static schedule.

Assume a 256 B/tick V publication port, an independent 16-score
per tick stream and a one-tick support update. Score service for
a panel can start at its V publication fence. Reserve the full
incoming V panel before writing. Both delayed and streaming ranked
routes pay the same scan timeline. The heap entry and
per-panel counter ledger is 8 B per candidate and 2 B per panel,
respectively. It grants the ranked operator's heap arithmetic
inside existing scan service. Report an archival common support
union as a separate favorable lower bound for fixed bank
placement. Only real normalized P is present in the archive.
Neither this source nor the timing model establishes streaming
readiness of normalized probabilities in native execution.

## Results

| Input resolution | Head cases | Dense support omits a V panel | Conditional dense retention peak decreases | Top-16 error ≤ 1/128 | Top-64 error ≤ 1/128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 72 | 5 | 1 | 45 / 288 | 72 / 288 |
| 512 | 72 | 6 | 6 | 46 / 288 | 53 / 288 |

All 11 dense cases with an omitted panel are from the first
attention block. Later sampled blocks have at least one nonzero
reader on every value panel. In the first block at 512, the
six head supports jointly cover panels 1 through 7 out of 9,
and differ by head. These are observed support patterns for
one image. They do not prove a reusable fixed mask.

In the specified streaming calendar, the six 512 cases reduce
the delayed dense V peak of 263,424 B to 98,304–163,840 B.
The one 256 case only avoids the 1,280 B last panel at the
peak. Top-16 and top-64 give peak reductions after the extra
panel-counter reservation in 17 and 7 head cases respectively
at 512, and in none at 256. The union of final ranked panels
across the capture still covers every panel at both resolutions.
The dense relative-error checks reject most sampled queries,
so the ranked support is an exact reader set for the separately
declared sparse operator and cannot be substituted as a
generally faithful dense implementation.

The eager fixed comparison uses 66,560 B, including its
1,024 B of accumulators, at both resolutions. At 512 this is
below every zero-support retention witness, even though it
does not rely on any zero probabilities. Thus the absence of
a reader can matter where exact V must stay parked, while
early consumption is a stronger capacity opportunity when
QK and P/V can use compatible schedules. The comparison does
not price matrix-array conflicts in eager P/V. Its result
bounds the case for changing the retention path before that
physical schedule is analyzed.

## Reproduction

[Hosted replay 50690228261](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50690228261)
used Python 3.12.16 and no additional packages to produce the
[record](result.json). The original capture digests are
verified when the archive is loaded.

```sh
python3 scripts/check_attention_rank_reader_retention.py --output /tmp/result.json
```
