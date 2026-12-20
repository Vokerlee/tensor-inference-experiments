# A static choice per block removes the oracle's feedback-service advantage

The [repeated-feedback replay](../2026-12-20-grn-fc2-feedback-precision/README.md)
compared uniform formats across two K128-aligned writes and found
isolated failures for static FP16 under the tighter budget. This replay
asks whether varying the format per input is useful after allowing the
compiler to choose a separate pair of formats for each identified block.

## Controls and physical budget

Reconstruct the same 192 ConvNeXt GRN-to-FC2 rows and enumerate
the 16 ordered pairs of FP32, BF16, FP16 and INT8 choices at K128
and K256. Keep inputs, weights, bias, matrix order and cut points
fixed. Check both the FP32 projection and its BF16 cast against the
unchanged FP32 feedback recurrence, at the existing relative L2
limits of 1/128 and 1/256. The four constant-format pairs reproduce
the archived errors. Round-trip every candidate payload and check the
reconstructed active lanes bitwise against the existing conversion.
There is no captured downstream residual for this GRN cut.

Use the strongest static pair admitted for every sampled row of a
block. This is a retrospective comparator with the block identity
known at compile time. It does not certify unseen rows. Compare
against a future-aware oracle that can choose any valid pair for
each row. A compact layout stores the 96 active lanes. The padded
layout charges all 128 output lanes. Compare free metadata with
a one-byte inline format tag on each adaptive record. Also charge
the archived causal guard's four bytes of propagated error state
when required. Round each record to a 256 B transaction. Storing
96 active lanes requires a writeback path that suppresses inactive
lanes and reserves their unused space for metadata. No extra
SRAM routing or packing timing is assumed. The service metric is
the number of exclusive 256 B reads and writes for the two
required checkpoints, at one transaction per model tick. Other
operations and overlap are outside the comparison.

## Results

At 1/128 a single static BF16/BF16 pair works on all three
blocks. The tighter 1/256 contract requires different pairs
at the same physical cost.

| Block | Rows | Valid static one-beat pair at 1/256 | Inline oracle fits 256 B, 128 lanes | Inline oracle fits 256 B, 96 lanes |
| ---: | ---: | --- | ---: | ---: |
| 0 | 64 | FP16 / FP16 | 0 | 64 |
| 1 | 64 | BF16 / BF16 | 24 | 64 |
| 2 | 64 | FP16 / FP16 | 1 | 64 |

A single pair covering all three blocks at 1/256 needs FP32
at both boundaries in this menu. Specializing by block identity
allows the pair in the table and removes the future-aware
oracle's service advantage. Every successful one-beat plan takes
four transactions, one read and one write per boundary.
The free-metadata oracle also takes four on each row.
With an inline tag and all 128 lanes persisted, only 25 of
192 rows can fit the 256 B record at both saves at the stricter
budget. Packing active lanes restores 192 of 192 feasible
oracle rows. It gives the oracle no additional reduction in
transactions over the fixed pairs. The causal guard still keeps
FP32 everywhere. Even with inactive lanes suppressed, it uses
eight transactions, against four for the static choices.
No admissible saving pays for a one-tick extra probe.

The [native LTX SiLU control](../2026-12-20-ltx-native-silu-order/README.md)
independently finds the same fixed mask for the matrix and
residual inputs to the vector receiver. Its archived static
witness covers 320 rows at 390 ticks. The [full-width Wan
control](../2026-12-20-grn-fc2-feedback-precision/README.md)
provides the opposite lane geometry. For its two two-save
patterns, fixed FP16 passes the RMSNorm and temporal contrast
tests in all 12 regions. With all 128 lanes active, adding an
inline byte to FP16 requires a second beat. These archived
controls use their original local contracts and do not provide
a transfer of the GRN arithmetic.

The experiment rules out a throughput advantage for adaptive
format selection in the tested two-write menu. A different
transaction geometry or incompatible quality requirements
within a single static block would change that question.
No conclusion about whole-network quality or real hardware
cycle counts follows from the local comparisons.

## Reproduction

[Recorded bounds, choices and archive digests](result.json.gz)
from [hosted CPU run 50601380559](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50601380559).
Tested source snapshot `snapshot/feedback-lane-metadata-frontier-20261220`.

```sh
python3 scripts/feedback_lane_metadata_frontier.py --output /tmp/feedback-lane-metadata-frontier.json
```
