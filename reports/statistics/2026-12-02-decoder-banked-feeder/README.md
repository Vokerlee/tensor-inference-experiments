# Decoder geometry under conditional bank-read layouts

The complete four existing decoder profiles are reused without numerical
weights or new model downloads. All1602 operator/bank/packing configurations
are retained;1440 satisfy dense groups=1 and whole-word channel packing.
The report preserves unsupported rows, all layouts, fixed-chunk counts,
whole-window repack payload, source hashes and two output-panel reuse sums.

For128banks,16-bit words, a256-byte aggregate bus and two values per word:

| Decoder | Convolution MACs in operators with fewer bank-conflict phases | Reduction in full-window read-phase sum |
| --- | ---: | ---: |
| Wan2.2 TI2V | 0.018304% | 0.004219% |
| LTX Video0.9.7 | 42.616034% | 17.495707% |
| SANA Sprint | 23.094937% | 8.936340% |
| SDXL | 15.719163% | 6.972543% |

These are geometry coverage and conditional phase sums, **not energy savings
or measured hardware speedups**. Windows include every kernel tap; padding
boundaries, overlap reuse, concurrent writes and routing cost are excluded.
At fixed packing, every layout requests the same payload word count.
Actual bank maps/ports, quantization metadata, numerical validity and output
cadence are not established. Four-bit packing results are also retained but
require an unconfirmed compute mode. Decoder-only MACs exclude denoising/text.

The fixed3/9skew already matches kernel-specific skew on the important3×3
cases. Banking is an existing baseline. LTX C128k3×3×3 gives18→14 modeled
read phases; main Wan C256+ layers already avoid this particular conflict
at two values per word. Keeping the negligible/negative cases avoids
extrapolating from a favorable small-channel toy example.

Producer and independent auditor are pinned by
`snapshot/banked-feeder-audit-2026-12-02` (42209456). The producer hashes in
the report bind its exact source. Inputs are the
[existing decoder geometry capsule](../2026-11-30-decoder-geometry).
The [method and commands](../../../docs/banked-feeder-model.md) reproduce
all rows. No tensor library is needed by these standard-library scripts.

`index.json` verifies the deterministic gzip payload. Decompress the indexed
file to a new directory, then run `scripts/audit_banked_feeder.py` against
those four original geometry files. Both original and fresh restoration
pass independent histogram/count/source/denominator checks:1602rows,
1440supported configurations,24summaries. The saved audit binds the restored
report hash. The auditor imports neither producer nor tensor libraries;
it does not replay physical bank routing or a producer/consumer schedule.
