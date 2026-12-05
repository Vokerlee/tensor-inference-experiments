# A shared adjacent-tile mask is weak at strict local error budgets

The simple common-mask composition does not justify a full engine/model trial
on these samples. Even an output-informed oracle removes only89/73 of110912
potential K256/N128 vectors at a per-region squared relative error budget of
2^-12. It also adds input transforms and increases nominal output-inverse work.
Larger omissions require larger local output errors. These are isolated linear
opportunity measurements, not whole-network quality or hardware energy results.

## Method and arithmetic boundary

Two previously captured native SANA decoder inputs provide24 convolutions and
16 adjacent4×4 output regions per operator. Each6×6 input patch contains four
adjacent F2 input windows. A2×2 orthogonal Haar acts on these four tile rows,
independently of the sixteen Winograd coordinates. This reuses established
linear-transform ingredients; generic basis composition is not claimed new.

All eight subsets of three detail rows are enumerated, protecting DC. One common
mask applies to every Winograd coordinate and channel/K group. The source oracle
maximizes omitted nonzero K vectors under a per-region source-energy budget.
An output-informed oracle instead uses the already saved FP64 convolution output
to price every omission. For a common mask, linear products and the Winograd
inverse commute with the tile-axis transform. Uniform channel bias cancels in
detail rows. Therefore omitted output-detail energies give the ideal real-linear
output error without an additional receiving multiplication. This is diagnostic
future-output information, unavailable to the proposed cheap source controller.

Independent tests execute all eight masks through explicit convolution and
Winograd products with bias on bounded integer fixtures. Independent matrix-form
audits check both real captures, all selected modes, spectra and work counts.
Different FP64 reduction orders use an explicit tolerance. No quantized receiver
or modified full decoder was executed in this screen.

## Output-informed opportunity and stronger accounting

The table uses all actual output panels: each operator's raw one-N128 count is
multiplied by ceil(output channels/128). Baseline is110912 potential nonzero
K256/N128 vectors per input. Local relative L2 pools the captured linear output
error/energy; it is not error after the remaining network.

|Input|Squared budget per region|Potential vectors after omission|Reduction|Pooled local output L2|
|---|---:|---:|---:|---:|
|Discovery|2^-8|108767|1.9340%|0.04351|
|Followup|2^-8|109052|1.6770%|0.04028|
|Discovery|2^-10|109955|0.8628%|0.02299|
|Followup|2^-10|110142|0.6942%|0.02292|
|Discovery|2^-12|110823|0.0802%|0.00454|
|Followup|2^-12|110839|0.0658%|0.00645|
|Both, separately|2^-16|110912|0%|0|

The source-only rule at2^-4 gives28935/29590 versus33088 vectors in the raw
unweighted one-panel sums (12.55/10.57% reduction), with local output L2
0.05939/0.06600. These unweighted sums must not be presented as complete
operator costs. At2^-12 it omits no rows on either input. All intermediate
budgets, per-region masks and layer-specific outcomes are preserved.

For four output tiles the usual F2 inverse uses96 N128 vector additions. A
shared mask retaining k tile-basis rows permits the legal order with24k+32
additions, including the later tile inverse; the unpruned alternative that
undoes Haar before Winograd uses224. Without omission, the composed method
therefore adds32 relative to ordinary F2. These are graph counts, before
natural-zero simplification, not executed device cycles.

At2^-12, panel-weighted inverse counts rise from105984 to141168/141192.
The input Haar adds17,891,328 scalar additions per input even assuming reuse
across N panels. The89/73 potential vectors correspond to2,916,352/2,392,064
padded MAC slots; logical active MACs can be fewer. These unlike operations
are not joules, but the complete inventory weakens a tiny vector-only headline.
Half scaling, quantization, source/transform buffers, filter residency, physical
interfaces and actual arithmetic still require costs. Equal-byte or peak-fit
claims are not established here.

## Decision and retained evidence

Preserve this narrow variant as a negative/limited result. A larger tile basis,
different masks, transformed precision or weight-aware cheap observer is not
ruled out by these four-row samples. However, the current strict-budget oracle
is already weak before deploying a selector. A full-model or engine extension
needs a materially stronger opportunity or cost argument first.

The useful methodological result is a cheap output-informed falsification for
this common-mask linear contract, supported by explicit arithmetic fixtures.
It does not replace complete changed-trajectory validation when a promising
approximation is found. [Complete spectra, decisions, reports, logs and audits](statistics/2026-12-05-winograd-tile-basis/README.md)
retain every case. The study uses existing data only; source/update costs,
numerical contracts and code are separate from physical target timing/energy.
