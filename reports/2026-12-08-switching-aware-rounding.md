# Bounded-error rounding versus lossless bus inversion

On the saved source episodes, rounding can reduce boundary transitions, but
most of the apparent gain is already available through lossless bus inversion.
The remaining gain comes with larger quantization error and does not establish
lower multiplier activity or whole-accelerator energy.

## Controlled source-only screen

Reuse three saved packing-eligible operators: thirty complex source families,
sixteen rows each and 61,440 code values. The shared source has two component
forms and is reused across all output panels. Keep the original live A8 scales.
No weights, receiving products, changed model forwards or new captures are used.

Compare nearest-even rounding with two causal alternatives. Raw-directed
rounding chooses an adjacent integer with fewer changes from the preceding
decoded code. Joint rounding chooses adjacent integers together with one shared
bus-invert flag per group. Alternative integers must stay within a declared
absolute normalized error cap; existing nearest-even zero codes stay zero.
The first row remains nearest-even, and each sixteen-row episode resets state.

For every group, test both inversion states. Within either state each scalar
chooses its better legal candidate; ties retain nearest-even. Then select the
less expensive group state, counting the flag transition too. This minimizes
that group's current transition count given its preceding encoded state. It is
not a global optimum across future rows or a network-error objective.

Bus-invert baselines use one flag per 8, 32 or 128 data bits and exactly recover
the integer codes. Changing integer values to lower communication activity is
an established approximate-coding principle; bus inversion and switching-aware
array layouts are also established. This screen does not establish novelty.

## Results and the comparison that changes the interpretation

For a 32-bit group, unencoded nearest-even data has 244,775 transitions.
Lossless bus inversion reduces data-plus-flag transitions to 207,567 (15.20%)
without changing the quantized values. Smaller groups reduce more transitions
but require more flags and encoder/decoder work; all sizes are retained.

| Rounding policy / error cap in scale units | Source SSE / nearest-even SSE | Extra encoded transition reduction over lossless baseline | Decoded-input transition reduction |
|---|---:|---:|---:|
| Nearest-even / 0.5 | 1.0000 | 0% | 0% |
| Raw-directed / 0.75 | 1.4114 | 1.52% | 6.42% |
| Joint inversion / 0.75 | 1.3837 | 6.82% | 0.78% |
| Joint inversion / 1.0 | 2.6216 | 13.97% | 1.76% |

Source SSE uses FP64 reconstruction with the original FP32 scales. Its increase
is a local diagnostic, not a measured final-task degradation. Conversely, an
absolute per-value error cap does not certify receiving products or network
outputs. These results cover the observed source order only.

The joint policy mostly improves the **encoded transport** edge. After decoding,
its numerical inputs need not have comparably fewer transitions. Neither
boundary count describes internal multiplier/accumulator glitches, clock
energy, SRAM accesses or physical routing.

## Cost and energy conditions

This changes neither payload width nor matrix work. Bus inversion adds flags,
encoder/decoder logic and state. Joint selection uses up to two eight-bit
candidate popcounts per scalar, comparisons and a group-state decision.
Raw-directed rounding followed by bus inversion additionally needs encoder
popcounts and separate preceding decoded/encoded vectors. The final inventory
keeps those costs separate. These action counts do not prove feasible timing.

Only under an explicit equal-energy-per-counted-transition model, with the
rest of the system unchanged, does a reduction `r` on an edge occupying a
baseline energy fraction `f` give `f*r` before overhead. The 6.82% point could
therefore save at most 0.14% overall if that edge occupied 2% of baseline energy.
For an illustrative 10% total target, even the 13.97% point would require the
edge to occupy more than 71% before paying overhead. These are conditional
sensitivity calculations; the actual fraction and bit capacitances are unknown.

Do not promote this variant to a major energy claim or a complete-model study
without evidence that a sufficiently large physical component benefits. Retain
it as a measured, currently weak tradeoff and a comparator for later co-design.
It does not reject all switching-aware rounding or approximate communication.

[Complete statistics and independent checks](statistics/2026-12-08-switching-aware-rounding/README.md)
preserve both exploratory versions, every policy and group size. The final
version corrects scalar reconstruction precision and explicitly separates bus
encoder work. All 630 transition records match the initial version; sixty
independent bitstring codec cases and 1,920 exhaustive two-byte group-choice
checks pass. Peak campaign memory is below 297 MB, with zero soft/hard/OOM
events. No model or output tensor archive is created.

## Sampling-order scope

The original captures use evenly spaced tile indices. Their serialized
sixteen-row episodes do not establish raster-neighbor traffic or deployment
probe failure rates. The [exact-code delta follow-up](2026-12-08-exact-code-deltas.md)
retains these indices and separately tests true neighboring direct windows
inside saved patches, under a different encoded-operator contract.
