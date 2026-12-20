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
projection from eight archived calls, and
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

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50646437795)
decoded every record exactly on 1,152 [SANA panels](result-sana.json)
and 1,280 [LTX panels](result-ltx.json). Arithmetic subtraction
without a correction changes 31,113 SANA words and 26,381 LTX
words. Reversing the original rounded addition therefore needs
additional information even when the update is known.

| Archive | Panels | Raw bytes | Independent exact code | Residual predictor | Subtract, addend already live | Subtract, addend charged |
|---|---:|---:|---:|---:|---:|---:|
| SANA | 1,152 | 294,912 | 251,584 | 241,184 | 81,056 | 251,584 |
| LTX 128 | 256 | 65,536 | 56,160 | 53,600 | 16,704 | 56,160 |
| LTX 256 | 1,024 | 262,144 | 224,640 | 211,424 | 66,080 | 224,640 |

These are storage bytes after 32 B alignment, with per-panel
selection between the proposed code and the strongest tested
standalone record. The residual predictor cuts another 4.1%
after standalone compression in SANA, and 4.6% and 5.9% in LTX.
It requires the residual's exact words again. When a subtracting
predictor has to pay for its own addend, every panel falls back to
standalone storage in these archives. At 256 B granularity the
individual records do not reduce provisioned bytes.

### Three possible late readers in SANA

| Representation | Settled at tick 23, bytes | Cohorts within 512 B | Peak with the original pending output, bytes |
|---|---:|---:|---:|
| Raw original panels | 768 | 0/64 | 1,280 |
| Independent exact code | 576–672 | 0/64 | 1,088–1,184 |
| Residual predictor, resident exact result | 576–672 | 0/64 | 1,088–1,184 |
| Subtracting predictor, exact result and addend already live | 192–288 | 64/64 | 704–800 |
| Subtracting predictor, charged addend | 576–672 | 0/64 | 1,088–1,184 |

The free-packing prefix in this table charges no arithmetic,
record motion or capture scratch. The pending vector outputs
already reach two full staging words in the archived bank
calendar. The fixed prefix therefore does not admit the
three saved candidates in any tested cohort, even granting
live residual and addend and free codec service. Packing
opaque variable-length packets with a shared 32 B assembly
line still leaves the residual-only case at 576–640 B at
disclosure. This also lets it use a three-panel independent
record with no per-panel padding. Its minimum is 544 B before
the assembly line.

The original drains of panels 0 and 8 are at ticks 10 and 22,
before disclosure at 23. If those residual words cannot stay
in their existing allocation, the favorable live-addend variant
can mix standalone records for drained targets with the
relative code for the remaining target. That needs 448–544 B
at disclosure and fits in 52 of 64 cohorts there. It still
does not solve the original live-prefix constraint. All
three panel writes occur within two ticks of their original
skip reads. The tested two-pass codec model would need to
hold the originals through the write or displace existing work.
The byte experiment grants no free encoder or decoder port.

This closes the tested correction formats as a replacement
for the three raw snapshots on the fixed SANA prefix. It
leaves a separate case where the exact addend and residual
already have downstream owners and the saved record occupies
a less congested region. The measured storage advantage
does not establish a time or energy benefit.

Reproduce with
`python3 scripts/residual_conditioned_retention.py --case sana --output result-sana.json`
or `--case ltx`.
