# Causal producer-range source gate

One complete report preserves all 18 existing native GRN source operands queried
at 2/4/6/8 bits. Each actual joined code/exponent array is compared with direct
FP64 quantization of original FP32 values. Code hashes/histograms, per-row lost-
information controls, receiver exponents and 216 declared source schedules are
retained in 18 NPZs and one log. Source operands and checkpoint remain pinned
regenerable parents; they are not duplicated here.

This is a numerical source-equivalence gate, not a changed-network or physical
energy measurement. Carrier cells use 128 INT8 values,128 side bits and one FP32
maximum; future queries must contain whole cells. Known continuation arithmetic
is not novel. BF16-cast and plain-byte controls intentionally lose information.

The ledger fully stages arriving vectors, finalizes ready fixed8 groups and
retains them through a statistics barrier. Service 1/2 is declared capacity per
abstract step, not physical cycles. Extra fine encoding and integer recoding
are explicit. Rows tiled by 1/32/full M change producer panel visits; actual weight
retention/reloads depend on integration. Source-only peaks exclude all other
operands, norm state, alignment, bank/port and PPA obligations. Deferred carrier
retention preserves future width queries, unlike eager finalized8 storage.

Reproduce from a clean source revision with the parent native capture restored:

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-producer-range-join
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_grn_producer_ranges.py --capture results/spatial-grn-native224-20261204/report.json --output results/grn-producer-ranges-rerun
```

Report source revision 22aee816 and hashes identify the executed code. All18
parents bind input-container and FP32 value hashes. Peak CPU process RSS 663,516 KiB;
two cores, MemoryMax 1800/High 1500 MiB and zero swap. No new models or data download.
