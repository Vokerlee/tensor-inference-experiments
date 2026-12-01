# Bounded lossless producer-width screen

Test whether exact narrowing of existing source codes can repay the extra
continuation side plane. This is a sampled container estimate, not an
implemented variable-length codec or a changed neural-network run. Width
detection/packing are known DPRed-style operations.

Each256-channel group uses its containing A8 grid. Eight32-value child
groups store their minimum two's-complement width, plus one continuation
bit/value for nonzero children. Each coarse group additionally carries four
child-descriptor bytes and a32-bit offset. Range headers pack globally in
pairs, avoiding an artificial odd-header pad per pixel. The aligned scenario
rounds each code/side/descriptor/offset group to32 bytes, with a separate
packed header stream. It is one explicit layout, not a physical minimum.

## Actual-data interior only

| Clip | Sampled calls | Unique sampled pixels | Unaligned saving vs fixed continuation |32B-aligned saving vs fixed continuation | Aligned overhead vs plain bytes |
|---|---:|---:|---:|---:|---:|
| bear | 38 | 11,470 | 7.4184% | 2.5725% | 9.5350% |
| vtest | 38 | 11,470 | 7.5798% | 2.6221% | 9.4793% |

No actual-data interior child group was all zero. Known spatial and causal
padding is separated in the archived reports; it must not be presented as
activation sparsity or as a gain over an implicit-padding reader. Including
those zeros would substantially exaggerate this compression opportunity.

The remaining aligned gain is modest and the continuation representation
still costs more bytes than plain INT8. Preserve this as a weaker extension
rather than implementing a variable-length memory interface on this evidence.
The continuation format preserves future raw-RNE decisions; plain bytes
provide a different numerical contract. Their full-model quality comparison
is recorded in the early-source and normalization controls.

## Evidence and scope

[Reports, complete width histograms, per-call CSVs and logs](statistics/2026-12-01-wan-producer-width-screen).
Only eight deterministic spatial rows per paired native call were captured.
Overlapping windows are deduplicated by native producer-pixel coordinate;
byte equality is checked on every repeated observation. Calls with C not
divisible256 are explicitly skipped. There is no claim of a full-network
width census, persistent-cache deduplication, hardware throughput or energy.

Both clean-source reports record5a4a26a8, retained by
`snapshot/wan-header-source-controller-2026-12-01`, script hashes and native
sample/capture hashes. The native samples are regenerable from the pinned
video-capture harness and checkpoint; they are not duplicated in this archive.
Two report objects and four CSV/log attachments were freshly restored and
hash-checked.

```sh
.venv/bin/python scripts/screen_producer_width.py \
    --capture results/wan-real-video-capture-20261201 \
    --output results/bear-producer-width-recheck
```
