# Decoder producer ownership and copy-only cache paths

Preserve eight complete shape-only ATen traces (initial and literal-options versions) and four independent geometry references for SANA-Sprint, SDXL, LTX-Video and Wan2.2. All convolution calls match their geometry references. The independent graph auditor reconstructs alias declarations, producer origins, source consumers and all source-summary totals. Fourteen tracer/auditor tests passed, including raw branches, mutation, unobserved state and corrupted graph declarations.

| Decoder | Candidate source storages | Convolution-exclusive storages | Copy paths without arithmetic barriers | Fully observed copy paths |
|---|---:|---:|---:|---:|
| SANA-Sprint |25|15|15|15|
| SDXL |33|33|33|33|
| LTX-Video |45|45|45|45|
| Wan2.2 |97|9|97|47|

The last two columns use literal-options traces. Wan's additional raw uses are cache clones. Allowing only explicitly checked clone/temporal-concat/zero-padding paths reaches candidate convolutions without other arithmetic. Fifty source paths have unobserved copy leaves: these may be final cache state and are not silently assumed dead. This is a conservative graph screen, not proof that a compressed representation supports every alias/grouping or that raw allocations have been removed.

A sum of source-storage sizes is not peak memory or physical traffic. MAC columns in audit/models.csv use the complete decoder matrix/convolution denominator, not whole-generation energy. Sources produced by upsampling are also reported separately through an excluding-resize MAC column because folding/fusion is a strong existing baseline. Residual raw readers must retain their numerical contract.

Reproduce from cached configurations with scripts/profile_decoder_source_consumers.py and the matching geometry reference. Rebuild the independent report with scripts/report_decoder_source_consumers.py --archive <this-directory> --output <new-directory>. All event graphs, metadata, source fingerprints and geometry records are retained in the immutable JSON archive; weights and activation values were not loaded.

Known optimized VAE implementations already fuse layout conversions, normalization/activation epilogues, causal assembly and cache refresh. Compare a future encoded-only graph with those fused baselines; an unfused native operation count is not an energy saving. Neither a copy-only path nor these meta traces establishes novelty, numerical quality or hardware throughput.
