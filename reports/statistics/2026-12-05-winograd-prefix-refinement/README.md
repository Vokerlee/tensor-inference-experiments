# Guarded source-cache refinement: complete evidence

Two existing SANA native captures supply24 convolution operators and16 sampled
6×6 input windows per operator/input. Three prefix-bound formats, two query
contracts, two backing layouts and three transaction sizes give1728 cases.
All48 packed prefix/mask containers, the successful report, independent audit,
initial failed preflight report and all three execution logs are retained.
Original captured inputs and frozen source arrays are regenerable parents.

The eleven-bit source code is reused from the existing BF16 rank codec. Small
values become unknown locally; original BF16 backing remains resident. Bounds
are derived from its header or use live tail maximum/minimum metadata. A
declared explicit FP32 F2 graph and containing POT8 quantizer are certified
before use; E7 fractional-state preservation is a separate optional contract.
Required source dependencies fetch the union of actual32/64-byte backing lines
under declared NHWC/NCHW alternatives. Two-byte cases are scalar diagnostics.

The original preflight used the wrong adapter row order for frozen source
comparison and failed before recording any operator result. Source snapshot
`snapshot/winograd-prefix-source-v2-20261205` corrects only this adapter and
records subsequent failures. The numerical interval kernel is unchanged.
The independent source is pinned by `snapshot/winograd-prefix-audit-20261205`.
Both tags are public. Thirty-five focused tests cover guards, physical address
unions, zero-header ambiguity, signed zero, threshold neighbors and corruption.

The independent auditor imports no producer codec, interval selector or address
map. It unpacks the source bytes, rebuilds a source from retained values plus
the saved fetched backing views, and evaluates direct FP32 matrix transforms
with an independent POT selector. Every code/scale/optional E7 identity and
backing union matches. It audits these captured point queries and read ledgers;
it is not a second universal proof of the interval policy for all possible data.

All48 native transformed sources match numerically;30 match byte for byte.
The remaining18 contain signed-zero differences from the declared graph.
No raw-FP32 bit-identity or arbitrary device-arithmetic claim follows. The frozen
observer used linear scales; preserving this study's POT query is not proof
that the entire older adaptive controller is preserved.

Ideal unique-cache footprints omit mapping/tags and physical bank packing.
Actual packet arrays contain repeated sampled views, whereas original backing
addresses are deduplicated and implicit padding causes no backing read. Raw
prefill is unchanged. Byte/operation counters are not joules or target cycles.
No receiving matrix multiplication, new checkpoint/data download, GPU execution
or complete modified neural inference is part of this study.

After restoring both native common-output and paired-observer captures:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_winograd_prefix_refinement.py --capture results/sana-discovery-common-winograd-observer-20261202/report.json results/sana-followup-common-winograd-observer-20261202/report.json --observer results/sana-discovery-paired-error-observer-20261202/report.json results/sana-followup-paired-error-observer-20261202/report.json --output results/prefix-refinement-rerun
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_winograd_prefix_refinement.py --candidate results/prefix-refinement-rerun/report.json --output results/prefix-refinement-rerun-audit
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-winograd-prefix-refinement
```

Use the respective source snapshot in a clean checkout for each command; exact
file hashes are recorded. The existing environment uses Python3.12.3/NumPy2.5.4
and repository requirements. Jobs ran sequentially at CPU2, MemoryMax1800/
High1500MiB and zero swap. Producer/auditor peak RSS was185340/213292 KiB.
Attachments are immutable hard links locally, avoiding extra raw-data copies.
