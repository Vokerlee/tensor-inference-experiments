# Causal cutoff information in a global exact top-five selector

The [packet-service comparison](../2026-12-20-topk-packet-service/README.md)
retains two exact lists for later even, odd or global requests. This
replay fixes the actual global top-five contract throughout. The
identity of the fifth score still depends on future input. Compare
which exact comparisons can be avoided with the codes from the staged
packet and whether knowing the final coarse cutoff adds anything.

## Fixed receiver and service

Keep the original FP32 inputs, coarse codebooks and source order for
both ConvNeXt cohorts and all gallery queries. Rank globally by
score and then index, and return the original score bits. The two
model captures exercise different score generators and share the
same rank rule. Verify the gallery hashes, native top-five indices
and vote with the inherited input routine. Retain the shared coarse
view as a resource assumption, now with just one global selector.
An application without that view would need a separate comparison.

Keep the earlier 128-score packet, 512 B input and 256 B state caps.
Choose the already published 24-tick paced split-port profile and a
single exact comparator for the global selector. Use the same
within-packet overlap convention, state-write and post-input read
charges. Compare the fastest of eager code-first streaming and eager
packet implementation on each input, with separate accounting for
backpressure. Keep the bounded deferred queue and its paid eager
fallback as an additional control.

The causal boundary policy first finds the five best coarse codes
using only the retained exact state and the current staged packet.
It retains every exact item above the cutoff and runs the FP32
comparison heap only at the cutoff, with capacity equal to the
remaining ranks. Lower codes leave no exact obligations for the next
packet. At most five exact entries cross a packet boundary. Two sets
of five entries and a five-byte code heap fit in 75 B during the
transition. Order the final five after the last packet. The optimistic
price reuses the already paid code pass. The priced implementation
first finds the cutoff and then scans the packet for exact selection.
Charge the first scan before comparison and let the second overlap
with selection service as in the original calendar. Count both at
128 codes per tick. The model grants that effective rate for code
selection and excludes circuit area.

A hypothetical early oracle may exclude codes below the true final
fifth code before any candidate selection. That cutoff is safe but
generally needs future scores. Compare a free cutoff and a version
with the two scans and one extra serialized tick to latch the value
before the first packet. Retain a flat, same-code control and record
the first packet on each input where the observed cutoff already
equals the final coarse code.

## Results

All 300 classifier rows and 100 gallery queries retain the exact
FP32 values and globally ordered indices. The reference in each
row is the faster eager policy for that row, which strengthens the
static comparison. Pace requires processing every packet within the
original 24-tick interval.

| Workload and policy | Keeps pace | Earlier than the eager envelope when stalls are allowed | Sum of completion savings in ticks |
| --- | ---: | ---: | ---: |
| Classifier, eager envelope | 276 / 300 | — | — |
| Classifier, bounded deferred | 300 / 300 | 24 | −450 |
| Classifier, causal cutoff with optimistic code service | 299 / 300 | 52 | 71 |
| Classifier, causal cutoff with paid scans | 299 / 300 | 28 | −231 |
| Classifier, oracle cutoff with paid scans and latch | 300 / 300 | 28 | −227 |
| Gallery, eager envelope | 100 / 100 | — | — |
| Gallery, bounded deferred | 100 / 100 | 4 | −150 |
| Gallery, causal cutoff with paid scans | 100 / 100 | 1 | −127 |
| Gallery, oracle cutoff with paid scans and latch | 100 / 100 | 1 | −125 |

The paid causal selector restores the required pace on 23 classifier
rows where both eager implementations stall. Its improvement comes
from how it performs exact selection, rather than privileged knowledge
of later scores. A free final cutoff changes the timing of the
optimistic causal policy on only two of 400 examples, saving two
ticks on each. Paying the scans and the hint still changes only
marginal cases: it restores pace on one of the held classifier rows
and improves the aggregate by four classifier ticks and two gallery
ticks. In comparison, the already available bounded selector
preserves the classifier pace on the entire sample at a later sum of
completion times. The data do not establish which policy would
preserve source pace for all future scores. On the flat same-code
control every policy stalls, and the eager lane stream remains
faster than the cutoff policy. For 400 inputs together, the paid
causal cutoff saves no aggregate completion time against the
per-input eager envelope.

The bounded exact ranking state is sufficient for the observed
pace gains. Extra information about the final cutoff buys little at
this fixed profile and provides no compelling reason to build a
future-cutoff signal. This result measures a packet-service model
with an assumed coarse consumer. It neither measures native matrix
output cadence nor includes the cost of realizing the code selector.

## Reproduction

[Hosted CPU run 50685670789](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50685670789)
from `snapshot/topk-global-cutoff-20261220` produced
[classifier 100](rows-100.json.gz), [classifier 200](rows-200.json.gz)
and [gallery](rows-gallery.json.gz). Run
`python3 scripts/check_topk_global_cutoff.py --capture PATH --output /tmp/result.json`
using either [parent capture](../2026-12-20-topk-packet-service/README.md),
or replace `--capture PATH` with `--gallery`.
