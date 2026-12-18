# Late operands after the first wide Wan temporal output

Use the 12 archived learned Wan windows of the
[joint-cell audit](../2026-12-18-wan-joint-temporal-cells).
The first of two adjacent outputs is already committed to the
same wide K128 arithmetic in every route. The middle two frames
remain live, and the fourth frame arrives next. Only the second
output may change arithmetic. The numerical receiver remains the
archived diagnostic difference after per-frame RMSNorm. The
window overlap and filters come from Wan; the difference is
an imposed downstream consumer. No unknown runtime choice of
which frame the native convolution reads is assumed.

Allow all eight direct late schedules with individual raw BF16
or E4M3 preparation for each of the three active source frames.
Also allow a Winograd late path that encodes the three active
planes. Plane zero feeds only the earlier output and is never
formed for this route. Direct narrow blocks and transformed
blocks have the same K256 issue geometry. The already committed
first output cannot share any of these late plane products.

Compare early packing of the available history with retaining
raw history and packing only after the fourth frame arrives.
In early Winograd pack the two transforms of the middle frames
and retain the earlier of those raw frames to finish the
third transform. A raw fallback to another route is possible
only while its source is still available. Charge out-of-place
destinations, the three relevant history/future frames, and
two moments in the lifetime: right before arrival of the fourth
frame and the maximum through late issue. The first output
and W8 coefficients are common or assumed resident, outside
the modeled activation arena.

The serialized controls use a 32 B/tick local activation port,
128 scalar operations per preparation tick, and one tick per
matrix issue. Pass the original finite reference before replacing any
wide work. Report the exact numerical oracle under four
arena sizes and compare with fixed choices that satisfy all
12 windows at the same tolerance. Timing remains model
service without overlap, physical data-bank scheduling or
the price of acquiring an admissibility certificate.

## Reversible history control

Separately test lossless storage of the two shared source frames
as E4M3 packets plus addressed BF16 corrections. The predictor
is the nearest BF16 value to the decoded E4M3 number. Store the
zigzag-signed difference between its BF16 ordinal and the original
ordinal. Choose a fixed bit width within each packet; a bitmap
identifies lanes held exactly as BF16 escapes. Use a raw packet
alias plus a format tag whenever coding would occupy more space.
The finite ordinal reconstruction is verified on every lane.
The byte model includes scale, width, escape bitmap and per-packet
format metadata. It estimates the packet size from bit widths
and counts without serializing an implementation-specific stream.

The capacity bound includes out-of-place history packing after the
wide anchor, the arriving fourth frame, and one 512-byte reconstruction
slot on readout. Raw aliases consume without reconstruction. Report
this as a reversible capacity comparison. The encoding/decoding logic,
coefficient reads and a realizable service schedule for the ordinal
codec are not priced as a speed claim.

## Results

The 12-window diagnostic uses a common wide first output and
relative tolerance measured after the normalized temporal
difference. Mask bits 0, 1 and 2 correspond to the earlier
shared frame, the later shared frame and the newly arriving frame.

| Direct mask or late lowering | 1/16 | 1/32 | 1/64 | 1/128 |
| --- | ---: | ---: | ---: | ---: |
| 0, all wide | 12 | 12 | 12 | 12 |
| 1, early shared frame compact | 12 | 5 | 0 | 0 |
| 2, later shared frame compact | 12 | 4 | 0 | 0 |
| 3, both shared frames compact | 10 | 1 | 0 | 0 |
| Each direct mask that compresses the new frame | 1 | 0 | 0 | 0 |
| All three late Winograd planes compact | 0 | 0 | 0 | 0 |

At 12 KiB, early direct mask 1 meets 1/16 on every window
and the exact per-window oracle chooses no faster route there.
The same arena covers only five windows at 1/32 with the
tested irreversible formats. A 14 KiB arena holds the
fixed-wide comparator, which attains the best admitted
serialized service (630 ticks per window). Early direct
mask 1 reduces the peak from 13,824 to 11,556 B at a cost
of 787 instead of 630 ticks. Packing the same mode after the
fourth frame arrives raises its peak to 16,164 B without
changing that serial service. This is a distinction between
the timing of committing the format and the total work.

Once the first output is already wide, all-narrow direct and
late Winograd each use 27 K256 issues. Winograd's former
opportunity to reuse plane products across both outputs is
absent. It takes 1,299 modeled serial ticks with early
preparation versus 1,101 for all-narrow direct. It meets
none of the tested tolerances in the late-only menu. This
result does not apply to a joint early choice where both
outputs can share the same plane products.

### Exact fallback with reversible packets

| History representation | Bytes before the new frame | Peak with the new frame and reconstruction |
| --- | ---: | ---: |
| Fixed raw BF16 | 9,216 | 13,824 |
| E4M3 packet plus exact BF16 ordinal corrections, range across windows | 6,384–7,798 | 11,504–12,918 |

All 216 shared-frame K256 packets use a reversible correction
record smaller than a raw alias. All original BF16 values are
recovered exactly. The per-window peak fits 12 KiB in six
windows and is below 13 KiB in all twelve. The restored
second product can therefore reproduce the wide reference
at a smaller occupancy than a fixed raw layout throughout
the sample, with no need to identify an admissible low
mode before dropping its raw history. This does not yet
establish lower latency than prepacking one history frame
or a physically implementable packed record throughput.
The memory model uses byte-granular placement, explicit
packet metadata and one reconstruction slot. It does not
include bank alignment or a codec's private workspace.

Reproduce with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-wan-late-temporal-operands/replay.py --output /tmp/wan-late-temporal-operands.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50323440508)
checked finite accuracy, literal service controls and the
per-lane reversible ordinal relation. The initial format-only
run and the final run agree on the comparisons they share.
[Evidence](evidence.zip) contains the certified choices and
per-packet capacity data. The [hosted log](hosted-log.json.gz)
preserves provenance.
