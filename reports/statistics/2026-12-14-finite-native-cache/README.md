# Finite native queries with sparse power exceptions

Frozen source `7caa3f6d0bd37d2edab489a15319765bd1d10247`, tag
`research/finite-native-cache-source-20261214`.
[First successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49212299071).
Eight interface contracts and the independent audit passed on the first attempt.
No local numerical execution, neural models or extra packages were used.

## Query contract and checked result

The reference prepares a native FP8 cache from a valid previously encoded scalar
witness block. It retains only source/version bindings, the fixed positive
absolute tolerance, format, power-of-two frame, native bytes and compact
exception bytes. Original words and the original parent maximum are absent from
the query interface. Preparation uses original BF16 words to form exceptions;
this acquisition cost is not removed by the source-free query contract.

Each nonzero witness equal to a power of two receives one signed byte locating
the original BF16 value relative to its virtual BF16 index. Other witnesses
receive no exception. The integer anchor for a witness above finite BF16 range
is never decoded as floating-point infinity. Signed zero identity is outside
the numerical error contract.

Queries check precision and grid conditions first, then nonpower range
violations. Only a remaining out-of-range power witness requests its side byte.
Duplicate coordinates fetch once per query; the first failing range test stops
further side reads. Prefix flag inspections required to locate a compact side
byte are explicitly counted. These are logical reference operations, not SRAM
transactions, cycles or energy. A successful query emits exact retained values
or included range endpoints within the original tolerance.

The new gate checks finite codebook distances for all **16,384 canonical scalar
inputs** from the immutable prior evidence, **22 native parent fixtures**
(21 encoded and one original FP8 refusal), **110 copied-view profiles** and
**2,747 target queries**. Every full-cache decision matches independent nearest
finite-codebook distance from the original selected values. All emitted bytes,
full source-error vectors and lazy-read traces are checked. The initial raw
refusal remains explicit and is not converted into a fictitious one-byte cache.

Targets are mathematical E4M3FN, E5M2 and symmetric INT4/INT8 books under integer
power-of-two frames. Logical INT4 still occupies one byte in this reference;
neither packed INT4 hardware nor actual device scale support is claimed.
Canonical scalar cases needing more than four significant bits are mathematical
profile tests, not claims that those cases fit initial FP8 storage.

## Matched controls

| Rule on the same target menu | Admissions |
| --- | ---: |
| Full witness cache with power exceptions | 1,443 |
| Exact membership of retained witnesses, no exceptions | 1,291 |
| Witness bytes with original-parent range guard | 1,272 |
| Previous nearest-group bytes with the same parent guard | 1,176 |

All three conservative controls are sound on this gate. Their differences are
properties of these constructed inputs and this menu, not estimated neural
network prevalence or measured acceleration. The two parent-guard controls
receive the same exact membership check after clipping. Their logical integer
extension is a scalar baseline, not a feature added to the old FP8 API.

A numerically **lossless native FP8 source cache** is also tried independently:
E5M2 then E4M3FN at each finest covering frame, with exact source membership.
It exists for 1,593 target queries and admits 861, matching direct truth wherever
available. Its different availability prevents treating 861 versus 1,443 as an
overall performance comparison. The tiny subnormal collision has this strong
baseline and is not a competitive compression benchmark. In the D/G fixtures,
one changed source coordinate creates different true clipping answers despite
identical bare witness bytes; other eight-significant-bit source values prevent
a numerically lossless FP8 source encoding in both fixtures.

Only **416 of 2,747 queries** need side reads. The gate records **6,872 exception
reads and 417,318 prefix flag inspections**; **2,331 queries** need no side reads.
No stored rank index is silently supplied. Cache payload is one native byte per
source value plus one byte per nonzero power witness, before headers, frame,
tolerance, bindings, rank/index, buffering and codec work. With every witness a
power, payload alone ties raw BF16. No memory, transaction or energy gain follows
from these decision counts.

## Independent audit and complete evidence

The auditor imports older raw-bit and finite-codebook oracles, not the new
candidate or producer. It checks every canonical mask, source recovery, native
state, query, output error and trace. Identical full error vectors are interned
losslessly in `errors.json`; each accepted answer references an integer vector
ID, without sampling. Six prescribed corruptions are rejected: canonical mask,
exception byte, missing view, target payload, error vector and read trace.
This verifies evidence consistency, not runtime authentication.

- [evidence.zip](evidence.zip): nine complete result/oracle members,
  153,400 compressed bytes / 2,717,182 raw bytes;
  SHA256 `8794308ad70afb1b3ae6a763d56afb9bcd07ec33b314e0e6e3db8c377637bdff`.
- [manifest.json](manifest.json): thirteen dependency hashes, immutable seed
  binding, source/tag/run/job, member hashes and verification resources.
- [hosted.log.gz](hosted.log.gz): complete hosted log including the full capsule.

The immutable prior ZIP is referenced by hash and seed record identity, not
duplicated. Old parent encoding and the old query menu are not rerun. Only the
two fresh D/G parent variants require fresh witness and old-RNE preparation.
The pinned sparse
[`finite-native-cache.yml`](../../../.github/workflows/finite-native-cache.yml)
uses Python 3.12.16 on bounded standard hosted CPU without caches or artifacts.
Wall times 0.58/9.09/14.16 seconds and peak RSS 27,584/38,388/62,324 KiB describe
verification only.

The gate does not machine-check the general proofs, native casts, MACs, FTZ,
GEMM results, network quality, model continuation or an adaptive controller.
It does not establish mathematical priority or optimal compression. The
all-ones endpoint assumption is essential; an excluded non-all-ones endpoint
counterexample is retained. Exact quantization-off behavior, tighter future
tolerances and changed source epochs require another valid representation.
