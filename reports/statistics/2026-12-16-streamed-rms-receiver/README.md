# Streaming admission through RMS normalization with a recomputed scale

This replay transfers the [streamed time-reserve policy](../2026-12-16-streamed-receiver-admission)
to a different receiving contract. Four matrix tiles contribute
disjoint coordinates to one normalization vector. The
convolution uses the matched hardware im2col and Winograd
INT8 prefix menus on captured SANA/LTX input tiles and
synthetic filters. The standalone GEMM fixture uses four
captured interior activation vectors and synthetic center
weights. A second receiver adds an unchanged residual formed
from selected captured activation coordinates with a fixed
gain of eight before normalization. These are imposed
receivers and not claimed to be native layers of the networks.

Both the reference and the approximation recompute their own
RMS denominator, with epsilon fixed to 2^-20 in the receiver's
physical units. This test assumes exact linear arithmetic
outside the declared operand quantization and ideal real
normalization. A tile contributes a lower bound on reference
energy, an upper bound on squared preactivation error and a
lower bound on its reference-error inner product. The common
receiver denominator scale includes the full epsilon
contribution before any tile is observed. A skipped wide
tile contributes zero error and may contribute zero observed
reference energy. This preserves legality of the wide suffix.

The energy rule uses the tangent bound for the unit vectors
obtained by augmenting numerator inputs with a common constant
whose squared magnitude is n times epsilon. The target RMS
output error is 1/32 or 1/64, and dropping that extra coordinate
cannot make the bound weaker. The alignment alternative also
admits a candidate when a certified nonnegative inner product
tightens the bound through the changed length. The diagnostic
energy control supplies only the full reference energy from
the start, while later candidate errors still arrive per tile.

The time guard uses the [compiled wide suffix](../2026-12-16-wide-suffix-transfer)
evaluated on live source, array, return, vector and buffer
clocks. Charge an observation after raw readiness only when
a wide fallback preserves the current time reserve. After the
observation, choose a candidate that satisfies both the
numerical bound and time reserve. The controls charge zero
or eight modeled slots, with all producer plans and receiver
contracts otherwise kept common. The time cut is the last
producer vector. The actual residual or normalizer execution,
statistic computation and policy overhead are not priced.

## Results

The following counts are strictly faster completions than
the no-observation wide baseline. Each has 32 settings.
The unchanged residual control has the same improvement counts.

| Producer, RMS tolerance | Epsilon floor, 8 slots | Prefix energy, free | Prefix energy, 8 slots | With alignment, 8 slots | Supplied energy, 8 slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Convolution, 1/32 | 0 | 8 | 8 | 8 | 20 |
| Convolution, 1/64 | 0 | 8 | 8 | 8 | 18 |
| GEMM, 1/32 | 0 | 16 | 16 | 16 | 26 |
| GEMM, 1/64 | 0 | 16 | 16 | 16 | 18 |

No tested trace finished slower than the wide baseline and
all final visible RMS errors satisfy their respective contract.
The alignment bound changed no chosen actions in this fixture.
The residual path changed one prefix choice under the 1/64
GEMM control for both prefix and alignment policies, while
the count of faster settings stayed the same.

At 1/64, a positive SANA/16 convolution case goes from 346
to 260 modeled producer slots with the eight-slot price.
A positive SANA/4 GEMM goes from 69 to 50. For that same GEMM,
supplying exact full reference energy instead gives 53 under
the greedy guarded policy. On the second tile it accepts a
more aggressively narrowed action and a tighter immediate
time reserve, 61 rather than 63. At the third tile the paid
wide fallback cannot meet the new reserve, so the policy
skips observation. The prefix-energy policy can observe and
narrow that tile and ends earlier. The convolution also has a
1/64 case where the supplied energy control takes 359 rather
than 357. These are counterexamples about this causal
selector, not about the optimum with additional information.
Both controls still beat their own no-observation wide baseline
in these cases.

The independent checker reconstructs residuals in original
filter coordinates or directly in the GEMM lattice. It computes
the visible RMS error with an exact signed radical comparison,
allowing the approximate scale to change. It replays the
wide suffix using a separate precedence graph rather than
the compiled formula. The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49761543802)
verified 1,280 final normalization cases, 5,120 tile steps
and 13,115 candidate timing reserves. The [archive index](index.json)
retains the complete replay. No native normalization rounding,
actual device time, energy or neural task accuracy was tested.
