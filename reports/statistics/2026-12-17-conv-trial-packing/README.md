# Per-plane validity and packed-output credits for two hardware lowerings

The [matched causal-width experiment](../2026-12-16-conv-causal-width)
supplies LTX and SANA BF16 input captures, common symmetric INT8
source codes, deterministic filters and the horizontal contrast
receiver. Implicit im2col uses the common source codes directly.
Winograd prepares 12 live planes. At the existing scale it issues
each plane as one K256 INT8 vector if every value fits [-127, 127].
Otherwise the plane uses two K128 chunks with exact BF16
representation. The audit independently reconstructs all integer
planes and verifies representability for the realized exponents.

Packing changes the physical issue width while preserving
the encoded convolution. Accuracy of the original source encoding
is separate. Five of 16 captured tile/width instances meet the
parent 1/64 squared-error-ratio test for that encoding. The replay
does not establish the original network's accuracy. Timing policies
retain the same wide values for fallback and the same result
reservation of 10,240 B.

## Move the check to the individual plane

Guard-first runs a serialized flag stage from the prepared plane.
Only admitted planes use the converter. Pack-first attempts
conversion for every plane of a geometry-defined prefix and uses
the output only after its flag settles. The same overflow
criterion and per-flag service price apply to both. The converter
latency, launch spacing, in-flight slots, raw source leases,
forward and return tokens, and inverse placement are explicit.
Before trying a plane, the decision to launch it depends only
on the declared prefix position. The result always takes the
wide path on rejection. No narrow value reaches the array before
its flag becomes available.

The separate flag stage assumes access to prepared values at
the declared service price. The model has no extra memory read
cost for guard-first beyond that price. Actual RTL latency,
power and storage for the flag computation, comparisons, range
tags and arbitration are outside this model.

At equal flag price, guard-first has a strictly lower certified
period in 208 of 512 paired unbuffered calendar settings.
Eight pairs have equal certified points and 296 have overlapping
intervals. Zero pairs prove a strictly smaller pack-first period.
Speed comparisons use disjoint lower and upper bounds, and
overlap is reported as unresolved. With independent stages,
no backpressure and the same guard price, ordering the guard
first preserves the two-stage completion time when every vector
passes. If some fail, it also removes their converter work.
This analytical statement has narrower premises than the
bounded-credit replay.

## Give the finished vector its own credit

The original schedule waits for the previous matrix issue to
finish before committing a converter output. An explicit extra
packed slot instead keeps one finished vector until transfer to
the feed completes. The in-flight conversion credit is separate.
The buffered controls use one or two such slots, up to 256 B
of packed payload per slot at C256, with the original scale
carried by the already encoded source. These controls retain
the same input and result reservations and the same narrow mask
as the original exact-peak path.

The credit is charged to every trial in the conservative
pack-first policy. A rejected trial has an empty output
lease because its packed data are discarded. The scheduler
checks link ownership, stage dependencies, raw and result space,
in-flight conversion slots and these packed leases. The extra slot
allows conversion to begin preparing later vectors while earlier
matrix work and link service are still in flight.

| C256 SANA, local inverse, FFFFR calendar | Fast converter profile | Slow converter profile |
| --- | ---: | ---: |
| Direct hardware im2col | 384 | 384 |
| Wide Winograd | 384 | 388 |
| Separate full-plane-peak pass | 294–296⅔ | 456–460 |
| Per-plane guard-first, one tick per flag, unbuffered | 290–295 | 410–413⅓ |
| Same guard-first, one packed slot | 206–208 | 406–410 |

Times are model ticks per four tiles. Of the 192 buffered calendar
settings per converter profile, the fast profile beats direct in
144 and loses in 48. All 192 slow settings lose to direct even
with the extra slot. Within the slow profile, adding a dedicated
packed buffer beats the matched unbuffered variant in 136
settings, tying in 32 and leaving 24 unresolved. The faster
converter exploits the new overlap in this model. The slower
converter remains limited by the rest of the charged service
chain. These results cover the tested full-width guard policy
and capacities.

## Reproduction

The [first replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50033627243)
verifies pack-first. The [second replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50033834071)
adds guard-first. The [final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50034338625)
agrees on all overlapping masks, bounds and schedules, and adds
the explicit packed buffer. The final archive contains 16 hardware
settings, 64 baselines, 512 unbuffered alternatives and 192 buffered
alternatives. It verifies 1,504 repeating schedule witnesses and
946,700 relaxed dependency inequalities. The archive index binds
all three runs and 48 source and input objects.
