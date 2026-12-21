# Conditional exact capture on the archived GRN calendar

The [late exact-reader replay](../2026-12-20-grn-late-reader/README.md)
adds a constructed consumer of the first row's
original 512 B BF16 head. Early capture in ticks
24–28 preserves both matrix output deadlines and
the side deadline within the 49,408 B local arena.
Here the same saved recipe outcomes and carry-in
of 23 port ticks are replayed on three recorded
blocks, both transition costs (0 and 8), and the
BF16+INT8 and INT8+INT8 recipes. There are eight
accepts and four rejects. The latter are two
source blocks at both modeled transition costs.
There is no new inference.

The control recreates all original early-capture
metrics for each selected case. The compact record
has two 256 B output beats. In the previous
replay the logged successful decision comes
after those beats. Here the capture starts at
the earlier certificate completion, before the
destructive write. Capture still pays four
serial port ticks and 512 B of backing.
Compare staging in the same arena, capture only
on accept with a resident reader on reject, and
a charged dedicated 256 B staging latch.
Both FC2 output deadlines are those of the
original matched raw side-reader placement.
Every new path retains the same numerical
recipe outcome and same side-reader interval.

| Capture policy | Local peak on accept | FC2 deltas from raw on accept | Local peak on reject | FC2 deltas from raw on reject |
|---|---:|---|---:|---|
| Archived early capture | 49,408 B | −14, −14 | 49,408 B | 0, 0 |
| At certificate, local staging | 49,664 B | −10, −10 | 49,408 B | +4, +4 |
| At certificate if accepted, otherwise resident | 49,664 B | −10, −10 | 49,408 B | 0, +3 |
| At certificate, dedicated 256 B latch | 49,408 B | −10, −10 | 49,408 B | +4, +4 |

All cases in each outcome class share the listed
value. On accept the staging overlaps the full
1,024 B projected pair and the 48,384 B records.
A separate latch avoids charging that overlap
to the local arena and still costs 256 B of
storage. On reject, capture delays the raw
path by four ticks even when its staging
fits. Skipping it restores the first output,
but the later exact resident read adds
three ticks to the final output. No tested
late policy preserves both guarded branches
at the original cap and deadlines.

These are modeled ticks for the original
fixed dispatch and serial capture protocol.
The comparison does not enumerate alternative
queue service, capture chained to an existing
read, or reuse of the projected-pair range
after the certificate. Those are different
service or storage contracts, not free copies.

```sh
python3 -B scripts/check_grn_decision_copy.py --output /tmp/grn-decision-copy.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50821965233)
at `461879f68a1e82c45502f6b0bde425015447867ed`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
