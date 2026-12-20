# Can the new residual help recover an overwritten BF16 skip?

The [shared capture experiment](../2026-12-20-shared-original-capture/README.md)
saves an old source word on its obligatory read. Its SANA prefix
would need three raw 256 B snapshots if the late reader's panel
were unknown until tick 23. Test a representation which keeps
a short correction relative to the already produced residual.

## Frozen comparison

Use the order of the represented BF16 words as a reversible
integer map, including the two signed zeros. Subtract the key
of the predictor from the key of the original skip. For each
128-lane panel choose a fixed-width zigzag record among 0, 2,
4, and 8 bits per inlier. A nonempty exception set uses a
16 B bitmap and complete BF16 exception words. Include the
record tag. Compare with the standalone exponent and E4M3
prefix codecs from the existing retention work and a known
raw BF16 record at its fixed address. A conditional record
can fall back to a tagged raw payload if it cannot be coded.
Decode every record and check the BF16 bits, including the
fallback and signed zeros.

For the first predictor the decoder needs the exact new
residual. For the second it needs the residual and the
rounded addend and computes BF16 residual minus addend before
applying corrections. Charge the actual addend representation
if it has no independent live owner. Both use the same
residual arithmetic. Take archived SANA skip, gate, and branch
projection from eight blocks across two archived stages, and
two independently archived LTX resolutions. LTX pairs the
original conv-in and the first block Conv2 samples at exactly
matched positions as in the existing native receiver cut.
The LTX residual is reconstructed using that checked ordering.

First compare per-panel raw and coded sizes at 32 B and
256 B granularity. For unknown SANA support compare the exact
three panels 0, 8, and 17 of each two-row cohort against the
512 B capture budget. Check both separate 32 B records and a
single packed stream, with its assembly line charged
separately. Give a free-packing screen with the original pending
output charged at every bank-calendar tick. When the evidence
arrives at tick 23, a coded predictor whose last reader was
already served must still retain exact residual words. Compare
the optimistic resident predictor with a conservative charge
for words past their original drain. Count separately the
predicted encode passes, the additional reads for the predictor,
decode and record service. This is a feasibility screen.
A passing byte count alone does not provide an executable
32-tick schedule, a new bank port, or a model of video quality.
