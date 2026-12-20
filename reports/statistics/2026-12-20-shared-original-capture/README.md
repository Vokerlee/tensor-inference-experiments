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
