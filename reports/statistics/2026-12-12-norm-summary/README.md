# Complete exact norm-summary evidence

Hosted [run 49002439029](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49002439029),
job 150722106709, source `6e7069dca984ef1f13ac1a9ef233f0c05df29e1e`.
Immutable tag: `research/norm-summary-source-20261212`.
The full log records Python3.12.16 and the owning NumPy2.5.4 pin. NumPy is
needed by the existing provenance helper; the bound implementations and
independent integer/Fraction auditor do not use NumPy arithmetic.

- `evidence.zip`: all 20,412 compact grid records in `grid.ndjson`,
  the complete producer `report.json` and independent `audit.json`.
- `hosted.log.gz`: complete successful job log, including thirteen tests
  and the original restoration capsule.
- `manifest.json`: exact file/capsule/log hashes and source/run handles.

The ZIP has 82,632 bytes and three members. Extract it into an empty directory.
`report.json` defines the ordered field names in every grid row. Ternary vector
codes use coordinate0 as the least significant digit, with digits0,1,2 mapped
to values-1,0,1. Every source/receiver vector is therefore specified exactly.
Records retain all source and receiving norm triples, global maxima, squared
per-output/full/grouped bounds, actual maximum squared and occupied groups
with their members. The 1,792,935-byte grid is complete, not a sample.

The report also retains all vectors and summaries for eight collision cases
(u1,2,4,8, two matrices each), every RN32 primitive/merge word for the u4
K64 check, and the complete fixed K64/p128 redundant bank. The immutable
workflow regenerates every case and reruns the independent oracle and
corruption controls without models, weights, caches or hosted artifacts.

All numerical execution used bounded standard hosted CPU. Local work only
read, retained and hashed bytes. The producer took0.46s/41,140KiB peak RSS;
independent audit0.98s/19,348KiB. These are replay resources, not modeled
hardware latency, live observer cost or accelerator energy.

These finite checks do not prove the universal real-vector inequality, its
novelty, a floating-norm implementation or neural prevalence. The complete
input definitions are necessary to preserve those scope distinctions.
