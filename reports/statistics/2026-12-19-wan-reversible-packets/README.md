# Reversible Wan history packets with late wide or narrow GEMM

This experiment asks whether carrying a ready E4M3 operand improves the use of
reversible on-chip history, compared with storing the exact BF16 words in a
format optimized for storage. It uses the same 12 captured windows as the
[post-anchor retention replay](../2026-12-18-wan-late-temporal-operands/README.md).
The first output has already committed. The late output uses two retained
frames and one newly arrived frame, with nine 256-lane packets per frame.

## Comparison

The fixed control holds BF16 words in place, two bytes per lane. The software
control stores the sign and significand bits of each BF16 word, packs exponent
offsets relative to a base, and optionally stores a bitmask and full words for
exceptions. It searches exponent windows independently per packet. The E4M3
layout uses a signed E4M3FN code per lane and a shared binary exponent. A packed
signed offset corrects the BF16 prediction within the same sign, with a mask
and full word for exceptions as needed. Its residual width also minimizes
record size retrospectively per packet. Either layout can keep the raw words
in place when the aligned compressed record would fill at least as much space.

The wide path reconstructs the original BF16 words. The narrow path reads the
E4M3 prefix directly or regenerates the same symbols from the BF16 words.
Exact word equality was checked for all 216 retained packets and for controls
with signed zeros, subnormals, mixed signs, widely spread exponents and an
isolated extreme value. Narrow values matched the existing numeric E4M3
encoder. Therefore wide and narrow comparisons between layouts preserve
their respective inputs to GEMM. Admission of the narrow result for a given
tolerance remains governed by the preceding receiver replay.

Aligned packet allocation is swept over 1, 16, 32 and 64 byte quanta. Packing
starts with both frames as raw history and allocates one destination record
before releasing its source. At late access the newly arrived frame occupies
4,608 raw bytes throughout the history read. History is released one packet
at a time, in source order. The model charges a 512-byte temporary slot for
full BF16 unpack and an aligned E4M3 temporary when re-encoding. A readable
E4M3 prefix takes no separate copy. These costs describe the retained history
and its access. The incoming frame's quantization and common output storage
are excluded from the comparison.

## Results at 32-byte alignment

| Layout | Retained bytes before arrival | Peak, wide | Peak, narrow | History bytes read, narrow |
| --- | ---: | ---: | ---: | ---: |
| Fixed raw BF16 | 9,216 | 13,824 | 14,112 | 9,216 |
| Packed BF16 exponent | 5,952–7,488 | 11,072–12,608 | 11,360–12,896 | 5,952–7,488 |
| E4M3 prefix with BF16 residual | 6,464–8,064 | 11,584–13,184 | 11,072–12,672 | 5,184 |

Packing BF16 fields used fewer bytes than the E4M3 layout in every window
in this cohort. When the late path requested BF16, the packed BF16 control
lowered the peak by a further 480–1,024 bytes. Nine windows fit 12 KiB with
packed BF16 and six with the E4M3 layout.

When the late path requested E4M3, the prefix saved unpacking and
requantizing 4,608 history lanes. It reduced the modeled peak by up to
320 bytes versus packed BF16 in eight windows, and increased the peak by
up to 224 bytes in the other four. Six windows per format fit 12 KiB for
this path. The peak comparison changes with alignment. Pack-once encoding
also writes an additional 480–1,024 aligned history bytes per window with the
E4M3 layout versus packed BF16. Its advantage depends on which representation
is read and when.

Initial range reduction, exponent-window search, residual-width selection,
bank conflicts, unpack throughput and any overlap with GEMM are outside the
cycle model. Both controls select their packet layouts with full source
knowledge. A streaming BF16 decoder with a fused quantizer could reduce the
temporary used by the software control. This comparison therefore supports
a storage and access tradeoff under explicit buffering assumptions. It has
no measured cycle, energy, or end-to-end inference claim.

## Reproduction

Run from the experiments repository using the committed capture and Python
standard library.

```sh
python3 scripts/replay_wan_retained_packets.py --output /tmp/wan-retained-packets.json
```

[Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50418997805)
produced [packet evidence](evidence.zip) and the [compressed log](hosted-log.json.gz).
The capsule SHA-256 is
`8ae56c38994bdb3bd03f4421f75ecc581b6b3a73bd6eea902f8a2f6300f51a33`.
