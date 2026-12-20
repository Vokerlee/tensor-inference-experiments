# A late GRN reader changes both the format reservation and the fallback

The [protected GRN/FC2 admission](../2026-12-20-grn-guarded-port-window/README.md)
allows a compact attempt at 23 ticks of carried result-port occupancy.
The receiver uses one matrix pipeline and preserves the raw fallback.
This replay first reproduces the original endpoint comparisons on three blocks and
both switch costs, including the 24-tick rejection counterexample.
It uses the same archived three blocks, the 49,408 B local cap,
the one-attempt compiler menu, and the original numerical certificates.

A fixed 28-tick external result-port reservation is then placed in the
gap between the first outputs, or near the first, middle or final
result-port demand after both unperturbed first outputs. Every route
sees the same absolute half-open reservation. In the tested calendars
these pure service requests preserve both deadlines. On a committed
record, the first output remains 14 ticks earlier and the final
output is 30 or 42 ticks earlier than the matched raw case. The
observed reject cases match both raw deadlines.

## Late exact source access

Add an independently timed reader of the first row's original 256
BF16 values. This constructed dependency requires the unmodified
512 B head, two result-port ticks, even after the first FC2 output.
Compare two legal placement choices for that reader.

- Keep its head resident until the reader completes. A compact
  record needs a separate address because overwriting the old one
  would change the later reader's input. The original range remains
  charged after the main contraction releases it. The model
  reserves the compact destination during the write.
- Capture the original head to backing when FC1 publishes it.
  Charge two 256 B result reads and two backing write beats
  serially over ticks 24–28, a 256 B local staging beat and a
  disjoint 512 B backing range. The original head remains available
  to FC2 until its normal release. Moving the side reader to the
  backing owner permits the original in-place compact commit.
  Backing supplies the late read at 256 B/tick, keeping the side
  reader's completion time. The comparison gives the raw incumbent
  and all prior static recipes these same two placements.

| Late dependency and layout | Local peak on accept | First FC2 on reject vs raw | Final FC2 on reject vs raw | Side reader |
| --- | ---: | ---: | ---: | --- |
| Pure service contention, no original-value requirement | 49,408 B | Equal | Equal | No value consumed |
| Exact head, resident | 49,920 B | Equal | +3 ticks | Same deadline |
| Exact head, early capture to backing | 49,408 B | Equal | Equal | Same deadline |

The accept cases refer to BF16+INT8 on all three blocks and to
INT8+INT8 on its accepting block. The two observed rejections are
from INT8+INT8. Both recipes have the same guarded attempt and
aligned successful record charge in this fixture. The extra 512 B
of local capacity would make the accepted result fit, but the
resident rejection would still finish three ticks late. With early
capture, the committed route again saves 14 ticks at both FC2
outputs. The receiver of the original head keeps its deadline.
The strongest pre-reciprocal static menu at 49,408 B issues no
format attempt. At 49,920 B the pre-certified wide route also
becomes competitive. The result concerns the selected port calendar
and fixed recipe guard. The independent-reader topology is a
counterfactual with an explicit read contract, and the data for the
certificates are the unchanged GRN archive.

## Reproduction

```sh
python3 scripts/check_grn_late_reader.py --output /tmp/grn-late-reader.json
```

[Hosted run 50671395779](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50671395779)
used the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/grn-backed-reader-20261220)
and produced the [combined replay](result.json.gz), with both placements,
old calendar checks and the matched deadlines.
