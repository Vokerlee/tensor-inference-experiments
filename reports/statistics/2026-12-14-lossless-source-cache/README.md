# Lossless source controls and late query budgets

Frozen source `6cf9387af27686c3577fc9adfb2374176cc749bc`, tag
`research/lossless-source-cache-source-20261214`.
[First successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49215915500).
Eight contracts and the independent audit passed on the first attempt.
No local numerical execution, neural models or extra packages were used.

## The strong-control result

The source fixtures previously used to check finite native witnesses are
highly repetitive. On **all 23 comparable witness caches**, simple word-exact
source frames use fewer retained bytes than the proposed witness frame.
This includes both fresh late-budget counter sources. Exact source retention
also supports subsequent tolerances without binding preparation to one budget.
These fixtures therefore demonstrate numerical correctness, not a practical
storage advantage over inexpensive exact-source coding.

| Constructed 128-value source | Selected exact source frame | Witness comparison frame |
| --- | ---: | ---: |
| `pos_D`, two distinct source words | 25 bytes | 198 bytes |
| `pos_E`, one repeated word | 6 bytes | 134 bytes |
| `pos_G`, three distinct words | 43 bytes | 198 bytes |
| `range_pos_D`, two distinct subnormal words | 25 bytes | 262 bytes |

The comparison counts explicit complete frames. Every frame includes a
one-byte mode and two-byte length. Exact controls additionally store either
raw BF16 words, a bit width and common prefix, or a sorted dictionary and
packed indices. The witness comparison additionally includes format and
signed two-byte scale before its native and exception bytes. That witness wire
is a **declared comparison layout**, not a feature retroactively implemented
in the earlier frozen source. Source/version/tolerance descriptors, allocation
padding, indexes and physical placement are external to these frame accounts.

The exact-source selector minimizes frame bytes among three classical controls:
raw words, common-prefix bit packing and a static sorted palette. It does not
optimize latency or energy and is not an implementation of C-Pack or BDI.
Existing hardware dictionary compression, for example
[C-Pack](https://doi.org/10.1109/TVLSI.2009.2020989), is relevant prior, rather
than a novel inference method introduced by this control.

Lower retained size is not a native-execution or energy dominance result.
Exact-source decoding and target conversion have costs; directly executable
native bytes can be useful under a different service contract. Conversely,
testing against raw BF16 and numerically lossless FP8 alone misses lossless
word codecs. No neural-network prevalence or optimal-compression claim follows.

## Exact source and finite query checks

The gate checks **27 source caches**: all 22 earlier native fixtures, including
the original FP8 refusal, two fresh late-budget sources and three codec-mode
controls. Every raw, prefix and palette frame independently reconstructs all
original BF16 words, including signed zeros. Each selected frame is canonically
the shortest complete option; ties prefer raw, then prefix, then palette.

There are **112 copied-view profiles and 2,751 target queries**. The first
2,747 target choices and their preserved truths come from the immutable finite
cache capsule. The new implementation obtains **1,444 admissions**, verifies
every emitted nearest target code and complete source-error vector, and
preserves every old truth. Only two new source parents are witness-encoded;
the old scalar acquisition and numerical candidate gate are not rerun.

The cache interface retains source/version bindings and exact frame bytes only.
The query receives a later exact nonnegative tolerance and no original tensor.
Dictionary entries are read on demand; query-local memoization transforms each
distinct selected raw word once and stops at the first numerical refusal.
Exact raw-word materialization provides a lossless route for a consumer that
needs original BF16 operands. Logical symmetric INT4 still uses a byte per
output code in this reference.

Full touched-byte offset sets are recorded, including headers and dictionary
words. Across this menu there are 3,787 decoded-word/target decisions and
37,602 logical byte touches under within-query reuse. These are counts of the
reference implementation, not physical transaction, cycle or energy measures.
They are not directly comparable with another implementation's prefix-loop
count or with a device's feeder bandwidth.

## A relaxed budget can require information already discarded

The two fresh sources repeat `137/128` or `143/128` over 128 coordinates.
At preparation tolerance `1/16`, both have the same finite witness cache:
value `9/8`, E4 frame 6 and no power exceptions. A later singleton E5 query
at scale -15 refuses both at the original tolerance. At the larger tolerance
`3/32`, only the first source is admissible: its nearest error is `9/128`,
while the second source's error is `15/128`. Both have that same fresh
covering exponent. The exact-source caches distinguish the answers.

Thus a fixed-budget query-preservation result does not automatically support
every relaxed future budget. The old API deliberately binds the original
tolerance; ignoring that guard would not restore missing information.
This is a finite information-loss example, not a new general coding theorem.

## Complete evidence and limits

- [evidence.zip](evidence.zip): all eight result/oracle members,
  42,805 compressed bytes / 947,532 raw bytes;
  SHA256 `b766f571eaa9493aa3d930a74687513b9af917d94b10c85c8b0a4a7be2289559`.
- [manifest.json](manifest.json): fourteen dependency/seed hashes,
  source/tag/run/job binding, member hashes and verification resources.
- [hosted.log.gz](hosted.log.gz): complete hosted log including the full capsule.

All three exact frames, selected modes, comparison frames, target payloads,
errors and read sets are retained. Identical complete error vectors and access
sets are interned losslessly, without sampling. Old sources are referenced by
immutable capsule hash and record ID, not duplicated. The independent auditor
imports older bitfield/codebook oracles, not the new candidate or producer.
Six corruptions are rejected: packed frame, selected mode, missing view, target
payload, error vector and byte access. This is not runtime authentication.

The pinned sparse
[`lossless-source-cache.yml`](../../../.github/workflows/lossless-source-cache.yml)
uses Python 3.12.16 on bounded standard hosted CPU without caches or artifacts.
Wall times 0.20/0.74/0.73 seconds and peak RSS 18,380/29,400/36,920 KiB describe
verification only. Native arithmetic, GEMM quality, controller continuation,
physical throughput, energy and contemporary-model source diversity were not
measured. The result strengthens the required baselines rather than selecting
a new compression algorithm as the research contribution.
