# Sparse high digits compress well, but matched post-transform weights stay smaller

Lossless packet storage reduces the regional method's prepared weight allocation
substantially. After applying the same formats to its strong post-transform
controls, however, regional weights still occupy 71346752 bytes including shared
scale payload, versus 66688512 bytes for post-F2 W8. Its smaller source encoding
does not remove that difference in the sampled aggregate. This is a storage
comparison, not a measured energy, traffic or complete-network quality result.

## Compared representations

The operands are the same 48 frozen SANA DC-AE operators used by the
[regional linear8 control](2026-12-05-spatial-linear-controls.md) and
[stronger post-F2 precision controls](2026-12-05-winograd-precision-controls.md).
Two captured inputs each cover 24 operators. No receiving products are added.

Live INT8 weight matrices have at most 256 rows and 128 columns. Actual packets
compare dense, CSR, CSC and bitmap layouts, with an explicit zero format.
Their 13-byte header records format, live dimensions and nonzero count. Sparse
indices/values are UINT8/INT8, and CSR/CSC pointers are UINT16. Dense payloads
store only the live matrix. A separate zero-aware live-dense control omits the
payload for zero matrices; physical 32768-byte padding is not its denominator.

Source vectors fit signed ten bits. Alternatives are low INT8 with optional
high-digit bitmap/values, zero packets and tightly packed fixed10 values.
Fixed10 also omits all-zero vectors. A five-byte source header and eight-byte
directory entry per packet are charged. The directory has a 16-byte header;
allocations end on a 64-byte boundary. Both tight packets and independently
64-byte-aligned packets are measured. Minimum-byte format choice is a reference
storage policy, not an implemented inexpensive streaming encoder.

## Prepared weight allocation

Weights and scales are byte-identical across the two captures, so these rows
describe one prepared representation per sampled layer set, not two compulsory
loads. The same post-W8 allocation serves A8W8 and A10W8; low/high digits share
their original scale allocation.

| Weight corpus | Tight packet allocation, bytes | Zero-aware live-dense control, bytes |
|---|---:|---:|
| Regional low | 65567360 | 65582592 |
| Regional high | 5710272 | 47769088 |
| Post W8 | 65582592 | 65582592 |
| Post W9 low | 65582592 | 65582592 |
| Post W9 high | 14391744 | 65582592 |

Regional high digits have 3072322 nonzeros in 65536000 live values, about 4.688%.
Selected packets are 630 zero, 111 CSR, 1086 CSC and 333 bitmap. Only 34 regional
low banks favor bitmap over dense. All post-W8 and post-W9-low banks select
dense. Post-W9 high selects 140 CSR, 979 CSC and 1041 bitmap. Thus the same
compression opportunity must also be granted to a higher-precision comparator.

Regional weight scale payload is 69120 bytes; post-W8/W9 scale payload is
1105920 bytes. With scales counted once, regional low/high totals 71346752
bytes, post W8 totals 66688512, and post W9 low/high totals 81080256.
These are sums of prepared allocations, not simultaneous buffer requirements.

## Source storage and matched totals

Each source corpus contains 8945664 values per capture, organized into 38912
vectors. Regional high digits contain 20980/22387 nonzeros, about 0.235/0.250%.
This current linear-scale result replaces any use of old POT-scale density to
estimate the linear method's buffers. All 5824 zero rows per input coincide with
native FP32 transform-zero rows; no new or lost all-zero row occurs here.
That observation is specific to these captures, not a general quantization law.

| Source corpus | Tight packet bytes, input 0 / 1 | Aligned packet bytes, input 0 / 1 | Scale payload |
|---|---:|---:|---:|
| Regional | 8126656 / 8142976 | 10226048 / 10227136 | 2432 |
| Post8 | 7962112 / 7962112 | 10225152 / 10225152 | 155648 |
| Post9 | 9323072 / 9311168 | 10613440 / 10595904 | 155648 |
| Post10 | 9635456 / 9629888 | 11231360 / 11222784 | 155648 |

The zero-aware fixed10 tight control is 9825792 bytes per input, excluding
scale payload. Regional packets therefore save about 17% against that control;
post10 selection saves about 2%. Against the matched post8 representation,
regional packets with their scales are slightly larger. Independent packet
alignment substantially reduces the regional advantage against post10.

Summing one complete prepared weight representation and one source traversal,
including scale payload but without adding alignment to those scale arrays:

| Case | Weight bytes | Source bytes, input 0 / 1 | Total bytes, input 0 / 1 |
|---|---:|---:|---:|
| Regional | 71346752 | 8129088 / 8145408 | 79475840 / 79492160 |
| A8W8 | 66688512 | 8117760 / 8117760 | 74806272 / 74806272 |
| A10W8 | 66688512 | 9791104 / 9785536 | 76479616 / 76474048 |
| A8W9 | 81080256 | 8117760 / 8117760 | 89198016 / 89198016 |
| A9W9 | 81080256 | 9478720 / 9466816 | 90558976 / 90547072 |

Regional totals exceed A10W8 by 2996224/3018112 bytes, about 3.92/3.95%.
Nine of 24 operators per input have a smaller regional combined allocation,
so pooled totals also do not establish a uniform per-operator ranking. The
earlier arithmetic study found A10W8 more accurate on every sampled operator
but using more matrix vectors. These separate axes remain a tradeoff.

## Materialization and compressed residency are separate interfaces

The implemented reference decoder zero-initializes a physical 256-by-128 bank
and copies the live matrix. Under a hypothetical single full-bank overwrite,
regional nonempty low/high banks require 120913920 written bytes; post-W8 needs
70778880. If masked writes preserve irrelevant INT8 K/N tails, corresponding
live-only writes are 113258496 and 65536000. Neither count is a measured target
transfer or a universal hardware requirement. Exact zero packets may skip
their computation instead of constructing a dense zero bank.

Compressed residency with inline decompression is an established alternative.
[NVDLA's unit description](https://nvdla.org/hw/v1/ias/unit_description.html)
places compressed weights and metadata in CBUF and decompression in CSC_WL
before CMAC delivery. It does not require the dense-SRAM expansion modeled
above. Decoder ports, metadata, FIFOs, weight delivery/programming and source
replay must be priced for that alternative. Existing
[CSR/CSC formats](https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf) and an
extra hardware implementation do not by themselves establish novelty.

The saved cold-independent packet-line bounds and line unions describe different
cache assumptions. Neither is observed traffic. Source storage counts one
traversal before N-panel/digit replay; prepared weights may include banks unused
by a particular fast/direct selector. Minimum-byte CSC may also be unsuitable
for a row-wise delivery deadline. This inventory does not establish a feasible
finite-port schedule or a target energy result. Reusing an original spatial
pixel does not generally allow reusing its integer code across differently
scaled regional windows.

## Verification and reproduction

Public source `0f698c7c` generated the native report and independent audit;
summary source is `750a07ba`. The auditor imports no producer packet codecs,
directory builder or materializer. It regenerates original quantized operands,
checks 655360000 bank values and 71565312 source values, rebuilds every complete
stream and checks its SHA256 and all read/allocation inventories. Saved witnesses
retain one actual packet per selected format/tag per operator/corpus. No full
new encoded weight/activation dataset is retained. The 48 witness containers,
all statistics, both execution logs and terminal queue state are in the
[capsule](statistics/2026-12-05-winograd-packet-storage/README.md).

All 57 affected tests pass, including damaged framing/metadata, signed values,
partial live banks, zero-aware baselines and scale sharing. Maximum RSS is
1029828 KiB for the probe and 1122852 KiB for the independent audit. Sequential
CPU jobs used cached models and bounded memory. Their runtime is not target
hardware runtime. Lossless reconstruction preserves the existing code values;
complete-network quality was not remeasured.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_winograd_packet_storage.py \
  --regional results/spatial-linear-linear-quality-20261205/report.json \
  --precision results/winograd-post-precision-v2-20261205/report.json \
  --output results/winograd-packet-storage-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_winograd_packet_storage.py \
  --source results/winograd-packet-storage-replay/report.json \
  --output results/winograd-packet-storage-audit-replay
.venv/bin/python scripts/summarize_winograd_packet_storage.py \
  --source results/winograd-packet-storage-replay/report.json \
  --audit results/winograd-packet-storage-audit-replay/report.json \
  --output results/winograd-packet-storage-summary-replay
```
