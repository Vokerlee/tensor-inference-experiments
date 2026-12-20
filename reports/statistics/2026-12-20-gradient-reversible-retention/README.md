# Reversible BF16 retention meets the payload budget before it meets the live budget

The [receiver-family certificate](../2026-12-20-gradient-receiver-certificate)
requires all 36 stripes to remain exact when the late gradient
coefficients are arbitrary. This experiment transfers the
[reversible Wan packet encodings](../2026-12-19-wan-reversible-packets)
to that ConvNeXt activation. Reversible storage preserves the early
FC2 contract and the complete late operand independently of the
incoming gradient.

## Fixed inputs and late read order

The primary input is the same nine 48-row cohorts with 768 BF16
features from the archived FC2 source. The raw live extent is
73,728 B. A separate captured ConvNeXt block supplies a transfer
control. Its GRN output is reconstructed using archived inputs,
norm and affine coefficients, then rounded to BF16 under the
declared sequence. It is not a native FC2 trace of that block.

The replay compares 256 lanes from one row with packets made from
four rows by 64 features and eight rows by 32 features. It checks
raw words, a single min/max exponent window, the previous
exception-aware exponent encoder and the readable E4M3 prefix with
an exact BF16 suffix. A DEFLATE byte control compresses the
sign/significand bytes followed by the exponent bytes within each
packet stream. Its service cost is unspecified. Every encoding
is checked by bit-exact round trip. The late operand is assembled
in feature-panel order with unchanged token order. A compressed
row packet spanning two K128 feature halves is decoded separately
for each half. The multirow alternatives avoid this reread.
The modeled argument assembly is common to the routes.

The individually allocated layouts align each packet at 32 B and
use eight descriptor bytes for each entry when packing is enabled.
Packing allocates the destination before releasing its source.
A multirow gather has a 512 B scratch slot. The next raw group
lands at full size, prior to conversion after the exact early read.
Packed records use one 512 B scratch slot at late decode. Service
assumes a serial 32 B/tick local port and one 128-lane pass per
codec operation. Encoder search, SRAM conflicts, command overhead
and main GEMM arithmetic are outside this model.

## Where the capacity goes

Ranges are across the nine original cohorts.

| Exact layout | Payload bytes | Settled bytes including directory | Peak live bytes |
|---|---:|---:|---:|
| Raw BF16 | 73,728 | 73,728 | 73,728 |
| Exception-aware exponent, row K256 | 55,732–55,777 | 60,928–61,024 | 62,496–62,624 |
| Exception-aware exponent, 4×64 | 55,694–55,741 | 60,704–60,960 | 62,816–63,040 |
| Exception-aware exponent, 8×32 | 55,640–55,691 | 60,480–60,736 | 63,840–64,096 |
| Readable E4M3 and BF16 suffix, 4×64 | 60,517–60,598 | 65,664 | 67,392 |

The simpler min/max code, DEFLATE byte control and all other
tested layouts also exceed the budget. The narrow view of the
E4M3 prefix is unused because the late reader requires exact BF16.
The transfer block shows the same outcome, with a best individual
packet peak of 62,144 B.

A second control concatenates exponent packets, each with a
two-byte length, into a slab for one ingress group and one late
K128 feature panel. Only each slab aligns to 32 B, and each slab
has one directory pointer. This avoids charging packet-level
padding at the consumer and verifies exact packet recovery by
reading the serialized slab. The exponent codec is unchanged.
The late reader consumes the whole slab and releases it after
that panel. The separate gather model charges one 512 B scratch
slot and one 32 B write-coalescing slot. The fused variant removes
the gather scratch and its extra local reads and writes.

| Slab geometry | Settled bytes | Peak with staged gather | Peak with fused gather | Optimistic fused service |
|---|---:|---:|---:|---:|
| 4×64 | 57,856–57,888 | 60,133–60,165 | 59,621–59,653 | 8,800–8,802 ticks |
| 8×32 | 56,608–56,640 | 60,417–60,453 | 59,905–59,941 | 8,722–8,724 ticks |
| 2×128 | 60,384–60,480 | 61,893–61,989 | 61,381–61,477 | 8,958–8,964 ticks |

The first two slabs fit after preparation and through the late
readout. They fail the 58,584 B limit while the new exact source
group is live through conversion. Even the fused variant misses
by at least 1,037 B on the primary cohorts. The smallest measured
fused peak on the transfer block is 59,622 B. The best exact
raw-with-backing control retains nine groups in 55,296 B, spills
18,432 B once and rereads that amount with direct assembly. At
16 B/tick backing, it costs 6,336 modeled serialized activation
ticks. That control already has lower modeled service than the
optimistic fused slabs before charging codec search or physical
contention.

The measured raw payload can justify testing a different producer
landing contract, because it is smaller than the target. For this
contract, more packet tuning cannot turn either of the tested
slabs into an on-chip schedule with the quoted live peak. An
implementation proposal needs a proved smaller transition or
a tighter physical backing limit. It would also need to preserve
exactness for the late arbitrary receiver.

## Reproduction

[Result](result.json) records input hashes, every cohort, packet
and slab sizes and the phase peaks. [Hosted run 50561751393](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50561751393)
uses source archived at `snapshot/gradient-reversible-retention-20261220`.

```sh
python scripts/gradient_reversible_retention.py --output /tmp/gradient-reversible-retention.json
```
