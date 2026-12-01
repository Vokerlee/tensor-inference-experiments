# Complete native receiving with source groups up to128: vtest

Two complete Wan decoder cases use the native encoder, indexed receiver and matrix-product backend: fixed-five A8/W7 and adaptive-min7 hybrid. Source cells have at most128 channels, matching one N128 producer transaction without requiring a following N tile. This is an arrival-compatible grouping condition, not an implemented hardware arrival pipeline.

Independent capture/source/geometry audits and a separate strict source-group contrast pass. All raw/images bytes, matrix work and aggregate precision decisions match the group256 controls. Representation fields are compared explicitly rather than hidden as arithmetic changes.

The producer representation is979,264,530 bytes for861,473,472 supplied source values, compared with974,217,654 bytes at group256: about0.518% more. Cumulative temporary INT64 cell-index capacity increases from284,442,624 to568,295,424 bytes per complete case. These are software materialization totals, not peak memory or a proposed hardware index stream. A structured address generator and its ports remain unvalidated. Raw vector/skip consumers and graph-wide liveness are not removed by this per-call representation.

Reproduce the geometry/output audit with scripts/report_temporal_paths.py and the matching raw-source/capture archives. Reproduce the isolated grouping contrast with scripts/report_source_groups.py and the group256 native-receiver archive. Each pair is named explicitly in audit/source-group-contrast.json. Payloads, array work and CUDA execution do not establish target-chip speed or energy.
