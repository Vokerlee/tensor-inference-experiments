# Attention packet selection with shared value panels

This experiment reuses 48 DINOv3 probability rows in 12 heads from
one image at two resolutions. It optimizes contiguous packet
partitions for (PV) under a common output tolerance. Each head's
captured (V) is encoded once in E4M3FN at a shared power-of-two
scale. For the BF16 path the decoded values are represented
exactly in BF16. The reference for the selection test uses BF16
probabilities and this same decoded (V). A second check compares
every selected result and the all-BF16 packet schedule with the
original captured (PV). All products and sums in these checks
use exact dyadic arithmetic.

A BF16 packet spans at most 128 keys and an E4M3FN packet at most
256. Except for the final tail, packets use their full reduction
width and start on 128-key boundaries. E4M3FN probabilities use
either direct nearest rounding at one scale per packet or exact
re-encoding of adjacent, independently rounded U4 blocks at a
common scale. The mixed menu includes both. Every issue charges
256 bytes of LHS input and one 512-byte FP32 partial with 128
output lanes. There are 64 active output lanes in the capture.
Each distinct prepared value panel costs 32 KiB once per catalog
load and is keyed by its span and format within the head. The
model assumes packed padded panels and reuse among all four query
rows. It accounts for panel storage and a possible initial load.
The cost of constructing the panels, round/pack overhead, the
accumulation schedule and hardware timing are outside this model.

The signed guard adds each packet's coordinate intervals before
taking the maximum absolute error. The exact oracle uses output
errors for every coordinate. Both choose a minimum issue count
among aligned partitions in the given menu. With individual
partitions each row has its own schedule. The shared policy uses
one partition and mode sequence for the four rows of a head.
This is a constrained sharing policy. The search objective is
issue count, with deterministic tie breaking. Finding the full
issue versus panel Pareto frontier across all row partitions
requires a different objective.

| Allowance denominator | Menu and guard | Individual issues | Individual panels | Shared issues | Shared panels |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | All BF16 | 288 | 72 | 288 | 72 |
| 64 | Direct, signed | 172 | 63 | 184 | 46 |
| 64 | Rebase, signed | 202 | 85 | 236 | 59 |
| 64 | Direct, exact | 168 | 42 | 168 | 42 |
| 128 | Direct, signed | 183 | 86 | 216 | 54 |
| 128 | Rebase, signed | 214 | 82 | 244 | 61 |
| 128 | Direct, exact | 168 | 42 | 168 | 42 |

The allowance is the captured probability mass times the largest
absolute captured value coordinate in the head, divided by the
denominator. The mixed menu matches the direct menu's issue and panel counts
in all tested settings. With denominator 64, the
shared signed policy uses 12 more issues than the individual
policy and loads 17 fewer distinct panels. With denominator 128
the individual signed policy needs 14 more panels than all BF16
despite saving 105 issues. For a fixed head and unchanged catalogs,
the extra load amortizes only when the number of repeated cohorts
times 768 bytes times the issue saving covers the extra panel
bytes. One observed head at denominator 64 saves two of 12 issues
and adds three panels, giving a transfer break-even at 64 such
cohorts under this reuse model.

Every signed selection satisfies its allowance relative to the
matched reference. For the direct signed path, 46 of 48 rows meet
the allowance relative to the original capture at denominator 64
and 42 of 48 at denominator 128, for both individual and shared
schedules. The wide packet reference has those same aggregate
pass counts. This check combines replacing the captured (P) and
(V) with the packet operands. It establishes no general task
accuracy, chip latency, or energy result.

The independent replay rebuilds the codebooks, intervals, exact
outputs and traffic ledger. It exhaustively checks the optimum
issue counts for both partition families in all 12 heads. The
[first hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49833925060)
completed the producer and stopped in the verifier on a missing
import. The [corrected hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49834151860)
completed both paths. Its frozen source and retained records are
bound by the [archive index](index.json).
