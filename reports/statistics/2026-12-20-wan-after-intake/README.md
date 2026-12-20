# The decision window after a common Wan intake

The [physical-prefix comparison](../2026-12-20-wan-common-physical-prefix/README.md)
found shared addressed paths when the remaining sizes are disclosed
just before the first differing frame is admitted. A side observation
at the end of that intake cannot select between writing the frame
raw and writing it immediately to backing. This replay treats the
landing as part of the common prefix and asks whether the later
decision still improves on fixed modes.

## Timing contract

For each splice pair with two or three common frames, enumerate
all reachable logical states at the first differing intake. Try
every raw or backed landing with the same operation in both worlds.
For each successor, the exact backward scheduler gives the latest
time at which each world can resume its own suffix. The smaller of
the two limits, minus the common landing completion, is the maximum
serial observation cost for that state and action. Check costs of
0, 9 and 18 ticks. The selected physical witness uses identical
addresses for every allocation through the landing. The inherited
address check verifies both suffixes without moving any survivor
at disclosure.

Repeat at two deadline choices. First attempt to match the
independent per-world optima. Then allow an excess of one tick less
than the established lower bound on the best fixed-mode worst
excess. The second test grants slack while still requiring a strict
improvement over every fixed sequence in the declared mode menu.
Its upper reference gives fixed modes arbitrary compatible logical
schedules and free address assignment.

A separate conditional overlap control grants an independent
observer that can start as soon as the input transfer begins. Its
cost fits within the 144-tick transfer for all three tested prices.
This is a service scenario. The main paid result holds the serial
port idle for the full cost after the transfer. Neither scenario
reserves extra payload storage for the observer.

## Result

At the independent optimum deadlines:

| Arena / read port | Common frames | Common landing actions at cost 0 / 9 / 18 | Maximum logical slack after landing | Physical witness at cost 18 |
| --- | ---: | --- | ---: | --- |
| 12 KiB / 128 B/tick | 2 | 4 / 4 / 2 | 127 ticks | 3,445 / 3,448 |
| 12 KiB / 128 B/tick | 3 | 14 / 14 / 11 | 265 ticks | 3,445 / 3,448 |
| 16 KiB / 32 B/tick | 2 | 0 / 0 / 0 | – | No common landing |
| 16 KiB / 32 B/tick | 3 | 3 / 3 / 3 | 31 ticks | 4,592 / 4,868 |

The counts are pairs of a prefix state and a landing action.
Some states admit both modes. Physical verification stops at
the first successful witness for each observer cost. A successful
state shares addresses through intake, including the newly
admitted raw data.

In the 16 KiB two-frame case, even the relaxed 4,656 and 5,212
targets leave only one common state before intake. Its first
continuation requires raw landing, and the other requires direct
backing. The conflicting actions follow from all exact logical
suffixes at these targets. Neither a free observer that reveals
after landing nor faster address assignment can recover the
advantage in this case.

In the three-frame case at 16 KiB the selected common raw landing
runs from tick 1,920 to 2,064 and has a 14,720 B modeled peak.
With 18 serial ticks before resuming the chosen suffix, both
physical traces still meet 4,592 and 4,868. The best common fixed
mode takes 4,868 on both inputs. Thus the lossless placement
choice retains a 276-tick gain on one of the tested inputs
with the other deadline held fixed. The 12 KiB witnesses retain
a much smaller two-tick worst-excess advantage over fixed modes.

## What the observer learns

Using the captured words of the first differing frame, the
[existing exponent-range bound](../2026-12-20-wan-second-frame-guard/README.md)
gives 3,104 B on the compressible path and 3,776 or 3,744 B
on the other path. The earlier threshold of 3,168 B separates
these two inputs at both comparison points. The packed sizes
verified against the archive are 2,976 and 3,648 B. The timing
test grants 9 or 18 ticks for this kind of observation. It
does not measure the cost of the hardware reduction.

The classification supports a binary selection among the
two compiled paths for these controlled input pairs. An upper
bound on one frame does not establish the needed bounds for
the future frames of an arbitrary input. Deploying a narrow
recipe on that observation requires a separate validity check
for the continuation and the cost of fallback under a wrong
classification.

Run `python3 scripts/verify_wan_after_intake.py --read-port 32 --output /tmp/port-32.json`
and repeat with `128`. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50623729736)
produced [port-32.json](port-32.json) and [port-128.json](port-128.json)
from `snapshot/wan-after-intake-20261220`.
