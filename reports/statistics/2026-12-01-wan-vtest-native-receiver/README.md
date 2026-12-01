# Complete native packed-source receiving: vtest

Two complete Wan decoder cases, fixed-five A8/W7 and adaptive-min7 hybrid. Source encoding, whole-cell indexed receiving/re-rounding and all matrix products use the explicit native engine library. The native reference still matches its capture. Both complete raw/images match the matched raw-source precision controls exactly; replacing the earlier Torch receiver also preserves all arithmetic/source counters and both complete arrays per case.

The native interface materializes cumulative INT64 cell-index tensors totaling 284,442,624 bytes per complete case. This is additional research-implementation temporary capacity, not peak resident memory or an assumed hardware index stream. A structured hardware address generator needs separate validation. The strict backend audit reports this implementation difference while requiring unchanged numerical/source counters. The workload audit independently derives padded index capacity and checks all 180 changed calls.

Producer representation remains 974,217,654 bytes for 861,473,472 supplied source values. It includes continuation/range metadata and preserves later receiving RNE without storing original BF16 values for those readers. Other raw vector/skip consumers remain live; this is not a persistent graph cache. No target-chip speed or energy follows from CUDA execution or these capacities.

See the immutable manifests, complete reports/arrays/logs, audit/strict-receiver-backend.json and all geometry/precision tables. Reproduce with scripts/report_temporal_paths.py, scripts/report_backend_replay.py, the native-complete reference archive and the original native capture/raw-source archives.
