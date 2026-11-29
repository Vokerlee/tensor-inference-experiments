# Reusable producer-grid encoding: first-operator comparison

Exploratory, 2026-11-30. [Full evidence](statistics/2026-11-30-producer-grid-input/README.md)
and [all 20 audited rows](2026-11-30-producer-grid-input.csv) preserve the
controls. This CPU probe uses one reused SANA latent, 32×32×32, and the first 128
outputs of its initial 3×3 convolution. It does not evaluate the full decoder.

The producer encodes each source pixel once on nonoverlapping spatial cells
with 32-channel groups. Windows reuse those codes, reconcile cell scales and
apply fixed integer transforms. Prepared INT8 weights, one final operand scale
per K256 and the FP32 inverse transform are held constant across matched
integer/floating-transform controls.

| Mapping | Post-transform INT8 relative MSE | Grid2 relative MSE | Grid4 relative MSE | Grid8 relative MSE |
|---|---:|---:|---:|---:|
| F2 | 0.0008590 | 0.0011027 | 0.0012021 | 0.0012808 |
| F4 | 0.0066590 | 0.0069948 | 0.0070949 | 0.0072900 |

Both 16-bit and 24-bit working variants are bit-identical to their matched
floating-transform outputs in all 12 cases. Scale spread is at most one bit,
and no source values change during reconciliation. This favorable low-spread
condition does not establish behavior at deeper layers or wider channel groups.
Source encoding itself still increases error relative to post-transform INT8.
F4 also has larger error than F2. These operator errors are not image PSNR
or a task-quality acceptance test.

The original BF16 source has 65,536 bytes. Unique INT8 payload is 32,768 bytes;
INT16 scale metadata is 512/128/32 bytes for grid2/4/8. For a hypothetical
256-byte transaction interface, the existing packed ledger gives:

| Producer cell | Independent aligned packets | Concatenated stream |
|---|---:|---:|
| Grid2 | 256 transactions | 130 transactions |
| Grid4 | 192 transactions | 129 transactions |
| Grid8 | 144 transactions | 129 transactions |

The uncompressed source occupies 256 transactions under the same assumption.
Counts come from `repeated(Packet(32*spatial**2,8,2),(32//spatial)**2)` with
explicit packing. They describe one source-materialization edge only. Actual
Torch storage uses bytes per code, and concatenated hardware delivery needs
staging/address support. Repeated window reads, working buffers, transformed
operands, weights and outputs are additional costs. Source payload reduction
therefore does not establish total traffic or energy reduction.
