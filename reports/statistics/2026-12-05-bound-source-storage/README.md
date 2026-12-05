# Bound-derived sign storage: complete evidence

Eighteen existing native ConvNeXtV2-Tiny pre-GRN source operands contain
8,580,096 FP32 values. Four containing symmetric POT quantizers (4/5/6/8 bits)
give 72 cases. A declared lower bound of −0.25 and the existing INT16 scale
header determine whether each group can omit its redundant sign bit. Narrow
codes are unsigned and zero-extend to the existing INT8 receiving lane.
Quantized codes and scales are unchanged; this is storage, not a new quantizer.

All 72 real packed payloads, scale headers, plane directories and diagnostic
width/minimum/maximum arrays are retained. The producer report and independent
audit report are losslessly compressed JSON; both execution logs are included.
The audit imports neither the producer codec nor its storage-count helpers.
It extracts bit fields directly, rebuilds codes from original FP32 inputs and
checks every code hash, diagnostic and counter. All 72 cases pass. The original
native tensors are regenerable parents, not duplicated in this capsule.

Counted bytes include code payloads, INT16 scales, UINT32 group-plane directory,
one policy byte and four bound bytes. Shape and precision are supplied by the
common caller contract. The NPZ is a numerical evidence container rather than
the proposed wire format: policy/bound metadata reside in its JSON report.
Signed-width32 and base-delta32 are stronger count-only sequential controls
including tags/bases and the same INT16 scales, not deployed hardware codecs.

Finite input checks establish this capture's bound, not a universal bound for
hardware approximations of a named activation. Random row access, burst
alignment, physical banking, decoder throughput, scale-readiness queues and
target energy are unmeasured. Source-code identity preserves the chosen b-bit
quantizer's errors; it does not establish equivalence to native FP32 inference.
The 4-bit case has no new whole-network quality validation.

Producer revision `283d8c11`; independent auditor revision `4f65f705`.
Reproduce after restoring the native parent capture, from clean source revisions:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_grn_bound_storage.py --capture results/spatial-grn-native224-20261204/report.json --lower-bound=-0.25 --output results/bound-storage-rerun
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/bound_storage_numpy_audit.py --capture results/spatial-grn-native224-20261204/report.json --candidate results/bound-storage-rerun/report.json --output results/bound-storage-rerun-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-bound-source-storage
```

Thirty-one focused tests pass, including corruption checks. Jobs used at most
two CPU cores, MemoryMax1800/High1500MiB and zero swap. Producer/auditor peak RSS
was 146064/98708 KiB. No model or dataset download was required.
