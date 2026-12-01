# Complete native GEMM and producer-codec replays: vtest

Four complete Wan decoder cases: fixed A8/W7 five-product and adaptive-min7 hybrid, each with raw BF16 input or the packed continuation producer representation. All matrix products use the explicitly selected native engine; packed-source cases also use its integer CUDA encoder. Every complete raw/image output matches the corresponding original raw-source precision control byte for byte. The independent audit verifies 360 changed calls and eight complete-array contrasts.

Each packed case encodes 861,473,472 supplied source values into 974,217,654 bytes, including continuation bits and range headers. The raw BF16 representation of these supplied padded native-call sources is 1,722,946,944 bytes. Raw-source shared range collection visits 9,084,469,248 values because windows overlap. These are declared representations/value visits, not physical SRAM/NoC traffic or energy. Other raw vector/skip consumers remain live in the reference; this is not a persistent graph cache.

The strict hybrid backend audit additionally matches all settings and call counters against the Torch implementation. The fixed-five native replay also enables shared source maxima relative to its older Torch reference: that comparison proves output equality but does not isolate a single backend change. Separate matched-observer controls are recorded independently. Native producer cases jointly change encoding placement and backend, so they are not isolated backend timing comparisons.

See the immutable manifests, complete output arrays, source revisions, execution logs and audit/ tables. Reproduce geometry/quality with scripts/report_temporal_paths.py plus the original native capture and raw-source archives; use scripts/report_backend_replay.py for the explicitly paired hybrid backend check. CUDA runtime is not target-chip latency or energy.

[Matched-observer fixed-five control](../2026-12-01-wan-vtest-matched-five-backend) now isolates the backend replacement and confirms both complete arrays and all call counters exactly.
