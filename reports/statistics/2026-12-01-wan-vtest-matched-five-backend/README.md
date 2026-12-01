# Strict fixed-five backend control: vtest

This complete Torch replay uses the same shared range observer, M1024 batching, A8/W7 quantization and five/direct policy as the earlier explicit native GEMM replay. Independent comparison confirms byte-identical complete raw and image arrays and all 90 arithmetic/source call ledgers. This resolves the observer-setting confound in the older fixed-five Torch comparison.

The workload audit separately verifies native capture, clean executed source, geometry and equality to the original A8 encoded arithmetic. See audit/strict-backend.json and the earlier native-complete archive for the native side; complete Torch outputs, reports and logs are retained here. This establishes numerical equivalence, not target-chip performance or energy.
