# Can an existing read capture the old value for a later reader?

The [SANA address witness](../2026-12-20-route-evidence-binding/README.md)
shows why the original skip must survive an extra reader even if
the residual already occupies the same address. The
[ConvNeXt argument handoff](../2026-12-20-gradient-argument-handoff/README.md)
pays an extra read of a staged FC2 argument for a later gradient
operand. Check whether both schedules can reuse the mandatory
first reader's data movement by tapping the existing stream.

## Frozen comparison

For SANA use the original two-bank residual cohort and the six
added-reader cases. Search both input/output striping and exact
event order at the original 5,632 B cap and record a separate
one-word larger cap. Compare delaying the write, explicitly
reading the old skip into storage, and capturing it on the
existing vector read. Capturing writes an additional register
destination but does not touch either SRAM bank again. The
saved word occupies one of two existing staging credits or an
explicit separately charged 256 B slot. Reading the captured
word and issuing a residual write share the staging output
selector and serialize. Include the strongest separate-address
control and all original residual outputs.

An eligible panel is declared before the compulsory read. Replay
both outcomes after the declared reader arrival. The no-reader
outcome can discard the already captured value without changing
the rest of the schedule. Check both residual BF16 words and the
old skip words on the late read against the preserved input.
To bound unknown support, count how many of the three possible
old words have already been overwritten on the frozen original
prefix when the support is disclosed after its last write. That
check assumes one raw word of state per candidate and no replay.

For ConvNeXt, transfer the protected capture to the same exact
gradient readers and the two preserved input constructions. A
512 B stream latch captures the packet alongside its compulsory
FC2 argument write. The same argument port still writes the
512 B relay destination separately. There is one live tap latch
and one already charged relay slot. Do not start another tapped
write until the previous stored packet reaches its final
retention destination. A second version releases the latch
as soon as the relay store completes. Its relay destination
remains occupied until final retention, so a new tap can
overlap the previous retention operation while both named
slots keep their original capacities. Untapped FC2 writes
keep their old dependencies. Check the original two result-port rates, one and
two FC2 slots, DMA 4 B/tick, all archived static retention formats
and the best paid reread control. Retain the same matrix
geometry, encoded contents, gradient receiver and byte caps.
The standalone capture latch is an added condition of the
tested datapath. Model ticks do not establish device timing.

## Results

The [initial CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50645670526)
records [SANA](result-sana.json). The
[pipelined FC2 replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50645807696)
records [both ConvNeXt inputs](result-fc2.json) and reproduces all
previous paid reread and sequential fanout results.

| SANA panel | Added reader releases | Wait, 5,632 B | Separate read into staging, 5,632 B | Fanout, 5,632 B |
|---:|---:|---:|---:|---:|
| 0 | 1 or 2 | 34 / infeasible | 34 / 34 | 32 / 32 |
| 8 | 9 or 10 | 34 / infeasible | 34 / 34 | 32 / 32 |
| 17 | 22 or 23 | 33 / 34 | 33 / 33 | 33 / 33 |

All completions are in model ticks. For the first two panels the
fanout keeps the original 32-tick and 5,632 B combination with
one fewer SRAM read than explicit capture. The preserved value
uses one of the two staging words until tick 16. For the final
panel the fastest plan at 5,632 B assigns one queue word and one
separate capture slot. With 5,888 B the separate read and fanout
can both achieve 32 ticks there. An entirely separate output
range requires 10,240 B and takes 32 ticks for every tested
additional reader. The added reader's output and the original
residual outputs were bitwise checked on the recorded BF16
cohort, including discarding the saved word on no readership.

The 32-tick, no-extra-byte schedules require a panel identifier
known before its compulsory read. If one of panels 0, 8 and 17
can be requested only after tick 22, the frozen original
schedule has already overwritten all three. Under a raw-snapshot
contract it would require 768 B of simultaneously saved originals,
larger than the whole 512 B staging queue before allowing for
pending output. This excludes that fixed prefix with one exact
raw capture per possible request. It does not exclude other
address plans or a different representation.

| ConvNeXt result B/tick | FC2 slots | Strongest paid reread | Sequential fanout | Pipelined fanout |
|---:|---:|---:|---:|---:|
| 32 | 1 | 21,696 | 21,696 | 21,696 |
| 32 | 2 | 21,632 | 21,632 | 21,632 |
| 256 | 1 | 7,808 | 7,712 | 7,712 |
| 256 | 2 | 7,712 | 7,616 | 7,616 |

Both input constructions give the same measured calendar
minima. At wide result service with two slots the fanned
result-SRAM route removes 15,360 B of argument rereads, keeps
the same number of relay writes and lowers the forward
completion by 96 model ticks. The subsequent gradient is
unchanged at 3,470 modeled ticks. The activation peak is
58,368 B. The tap needs 512 B in addition to the prior relay
slot within the separate argument reservation. At narrow
result service the packed winner still ties after removal of
73,728 B of argument rereads. Pipelining supplies no further
gain for the fastest route. A slower packed alternative at
wide result service gains 42 ticks from splitting the two
lifetimes and remains behind the result-SRAM route.

The design opportunity is the conjunction of a known capture
target, a compulsory first transfer, and a place that can hold
the captured value through the last reader. Removing a physical
read alone cannot predict a gain on a different resource profile.
The ConvNeXt comparison preserves the existing exact packet
and gradient reference arithmetic and changes the calendar.
It does not run native backpropagation.

Use `python3 scripts/shared_original_capture.py --case sana --output result-sana.json`
or `--case fc2` for the ConvNeXt profiles.
