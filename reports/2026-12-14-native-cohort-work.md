# Source-count certificates for native BF16/FP8 work

The first hosted run verified all 192,285 declared source profiles, eight
native arithmetic cases and fifteen convolution layouts. Known source counts
can certify a strictly smaller native issue count without knowing which cells
are safe. Such a certificate neither identifies an executable safe pair nor
pays for acquiring that count. Matching and cover duality are existing methods.

## Fixed program and measured object

Each source cell has128 BF16 values: its first value is
`1 + (1-safe)/128`, and the other127 values are one. A request concatenates
two cells into `M=1, K=256, N=128`, with an all-one RHS. The baseline uses two
BF16 K128 issues and an explicit FP32 partial merge. The adaptive program
uses one FP8 K256 issue only when both cells convert exactly at scale one;
otherwise it executes the baseline. E4M3FN and E5M2 are checked separately.

All128 output words are bit-identical under the legal adaptive program and
the baseline: their value is `256 + (2-safe_i-safe_j)/128`. Forced FP8 on
every unsafe case actually disagrees. The candidate executes all128 columns;
the auditor independently reconstructs conversion and arithmetic with integer
dyadics. A saved intermediate trace describes the first column only.
Nearest-even FP32 arithmetic is an additional model assumption, not a claim
about the arithmetic of an unspecified accelerator.

The counted object is **ideal native vector issues**, each with256 bytes of
array-LHS payload. For repeated source-pair requests with weights `w_ij`,
baseline count is `2 sum(w_ij) + tails`; saving on source flags `y` is
`sum(w_ij y_i y_j)`. These counts do not measure cycles, energy, source reads,
RHS service, result retirement or conversion. The rank-one RHS also makes
this a deliberately easy host computation, not a host-speed benchmark.

## Complete finite checks

| Family | Coverage | Independently checked result |
|---|---|---|
| Native primitive | All four source pairs, both FP8 formats | Complete128-word outputs, conversion, guard, grouping and first-column trace |
| Labeled graphs | All1,099 simple graphs on1–5 vertices; every source subset | All point costs and every count-conditioned minimum/maximum |
| Repeated disjoint pairs | All363 families with0–4 pairs,0–2 isolates and weights in `{1,2,5}` | Sorted-weight extrema equal the literal full-cube extrema |
| Valid3×3 source layouts | Fifteen shapes; every safe count | Literal coordinates/aliases, tails, matching/cover and zero-saving witnesses |
| Structural controls | Full cubes for K3,3 and a triangle | Positivity, exact amount and graph-class restrictions remain distinct |

For `n` source cells and a matching of size `q`, every `m`-safe source has
saving at least `max(0,m-n+q)`. On bipartite graphs, a matching and equal-size
vertex cover certify a strictly positive guaranteed saving exactly when
`m > n-q`. Every nonpositive canonical case includes a concrete zero-saving
source subset. This uses classical matching/cover duality; the finite run
does not prove a new graph theorem or general complexity result.

Exact amount requires more information: K3,3 with four safe vertices has
minimum saving three, while the matching bound is only one. A triangle with
two safe vertices already has minimum saving one; its nonbipartite class
precludes applying the bipartite zero-witness construction.

Canonical layouts use tap-major, channel-contiguous128-value cells and fixed
consecutive pairs. Shapes are `(H,W)` in `{(3,3),(3,4),(4,4),(4,5),(5,5)}`
and `C` in `{128,256,384}`. The candidate reuses only source identities from
the existing feeder; its older packed storage/service model is not used as
a native FP8 cost model. The auditor reconstructs coordinates independently.
For example, `(3,3,128)` has9 source cells, matching size4 and positive
guarantee from6 safe cells; `(5,5,256)` has50 cells, matching size25 and
positive guarantee from26. Full certificates remain in the evidence.

Six false claims were rejected, retaining complete malformed inputs:
unsafe FP8 claimed exact; FP8 grouped as K128; a foreign source alias;
K3,3 matching bound claimed sharp; an invalid triangle zero-saving witness;
and native issue counts relabeled measured energy. Eight unit contracts passed.

## Provenance and limits

- Source: `a7fbb4a50b3b7fa20885dd4454260627f6a0c107`;
  tag `research/native-cohort-work-source-20261214`.
- Preimplementation protocol SHA256:
  `a1c66d3ea758c275d112dc42569921681cc870afc01ed9ada9d12e90aed4abdb`.
- [Hosted run49300794017](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49300794017),
  job151692238991, attempt1, all steps successful.
- [Complete evidence](statistics/2026-12-14-native-cohort-work/evidence.zip),
  [full log](statistics/2026-12-14-native-cohort-work/hosted.log.gz) and
  [manifest](statistics/2026-12-14-native-cohort-work/manifest.json).
  Seven-member ZIP101,730 bytes, SHA256
  `54b1cba589ef4461be46d99a0a33d5834c4d747edd73e3e6922c736801769dd9`.

The protocol preceded implementation and the source/tag preceded execution.
A procedural deviation is retained explicitly: the local hash-manifest write
failed because `python` was unavailable, but dispatch proceeded. That manifest
was recorded afterward with `python3`, so this is not a fully preregistered
source-hash manifest. No source was changed and no run was retried.

The frozen workflow lists exact reproduction commands and ten bound source
files. Ubuntu24.04/Python3.12.16 standard hosted CPU, stdlib only. Producer
wall time1.22s, independent audit0.53s, maximum RSS47,028KiB; these are
verification costs. No cap was reached, model downloaded or local research
numerical execution performed. Classification, graph preparation, shared-scale
admissibility, actual safe-pair selection and conversion remain paid. No trained
network frequency, task-quality benefit, complete timing/energy improvement or
new general scientific apparatus is established by this finite construction.
