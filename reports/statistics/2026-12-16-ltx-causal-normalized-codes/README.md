# Panel-causal precision at a recomputed LTX RMS boundary

The [decoder trace](../2026-12-16-decoder-channel-readiness/README.md)
records a reduction over all 1,024 channels after LTX call 0,
followed by reciprocal square root and multiplication with the
original tensor. The experiment replays 160 captured call-0
positions from two resolutions of one clip. It applies the same
receiver to 480 positions from three other captured calls as a
separate diagnostic. The first seven N128 panels are retained,
and the eighth remains exact. The receiver uses real arithmetic
with epsilon \(10^{-8}\). The new recomputed denominator uses the
retained panels and the last exact panel.

## What the causal test guarantees

Before any future exact panel arrives, the observer tracks the
original prefix energy, retained prefix energy, and their cross
moment. Add the common epsilon mass to them to obtain \(A,B,C\).
If the exact suffix contributes energy \(T\), the augmented
normalized cosine is \((C+T)/\sqrt{(A+T)(B+T)}\).
For tolerance \(1/k\), the required squared comparison is
\[
 4k^4(C+T)^2-(2k^2-1)^2(A+T)(B+T)\geq0 .
\]
For a nonnegative numerator, its minimum over the available
suffix interval is determined by the vertex of a convex
quadratic or an endpoint. Without lookahead the allowed
suffix energies are all nonnegative values. With one panel
lookahead the next original panel provides a lower bound.
Keeping any later panel exact preserves the previous guarantee
by restricting the set of possible suffixes. A synthetic
gain case demonstrates that a decision certified only at
`T=0` can fail when an exact suffix arrives.

The causal methods encode each candidate panel using INT4,
E4M3FN or the original exact format. The existing original-denominator
baseline uses the [prior prefix budget](../2026-12-16-ltx-rms-prefix/README.md).
The new methods pair the robust recomputed-denominator test
with fixed covering INT4, least-squares fitted INT4 or
energy-matched INT4. The fitted and energy-matched variants
use a rounded four-bit gain significand and charge two
header bytes per INT4 panel. The E4M3FN panel choices stay
fixed. The offline references search every feasible allocation
of these same format choices with the exact last panel
available. They minimize bytes under the augmented chord
certificate, which is sufficient for the visible RMS test.

## Retained payload

All adaptive methods meet the visible recomputed RMS budgets
on the replay. The table gives median and maximum bytes for the
seven retained panels at the 160 traced call-0 positions.
The exact format for all seven costs 1,792 bytes.

| Tolerance | Original reference energy | Recomputed, fixed INT4 | Recomputed, fitted INT4 | Fitted with one-panel lookahead | Offline fitted format allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1/16 | 903 / 903 | 903 / 903 | 840 / 903 | 840 / 904 | 777 / 840 |
| 1/32 | 903 / 1,030 | 903 / 1,030 | 903 / 1,030 | 903 / 903 | 903 / 903 |
| 1/64 | 1,411 / 1,665 | 1,411 / 1,538 | 1,411 / 1,538 | 1,411 / 1,538 | 1,284 / 1,411 |

On the other 480 positions, fitted INT4 lowers the causal
median at 1/16 from 647 to 462 bytes under the recomputed
receiver. The original-denominator policy uses 711 bytes.
At 1/32 one-panel lookahead lowers the fitted median from
903 to 841 bytes and the maximum from 1,221 to 1,095.
At 1/64 the fitted median with lookahead is 1,411 bytes,
compared with 1,538 without it, at the same 1,665-byte
maximum. Energy-matched fitting changes six allocations
across all 640 positions at 1/16 and none at 1/32 or 1/64.
The fixed-format zero-tail test changes two allocations at
1/16, with no observed tolerance failures. The synthetic
case and the proof distinguish its guarantee from the
half-line test.

Full INT4 storage of the seven panels takes 450 bytes
with a shared fitted scale and 462 with separate fitted
scales. Neither meets 1/16 on any of the 160 positions in
call 0. Choosing the shared scale requires access to the
seven original panels, and lookahead requires a ready
next-panel statistic. The byte counts exclude raw staging,
observer computation and physical execution times.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49864062776)
checks 5,292 finite controls and the 640 row records.
The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49863661642)
checks fitted codes before adding energy matching and one-panel
lookahead. Both logs and the full statistics are bound in the
[archive index](index.json). No network task or device energy
is evaluated here.
