# Propagated source diagnostics: asymmetry and exact h6 reconciliation

The new diagnostic run preserves every previous frozen and complete-decoder
result. It adds current layer-input moments, source scale-spread histograms,
right-shift counts and exact trailing-zero normalization histograms. Source
alignment at h6 changes no encoded source values in the six selected ordinary
convolutions of either small decoder run. Their approximation therefore already
exists at the initial producer quantizer and prepared weights; the h6 grid
reconciliation adds no source rounding in this scope.

## Observed inputs at256px

The same six C512 residual convolutions are modified. Both policies use matched
W8 banks; observations below use propagated producer-pre8 inputs. The first
selected input is identical between raw and producer policies; later inputs
reflect each policy's preceding computation.

| Layer | Minimum / maximum | RMS | Negative values |
|---|---:|---:|---:|
|2.1.conv1|−99.5 /106|6.3524|51.85%|
|2.1.conv2|−0.279296875 /258|10.3082|71.91%|
|2.2.conv1|−99 /105.5|6.3414|51.46%|
|2.2.conv2|−0.279296875 /360|8.5014|78.57%|
|2.3.conv1|−99.5 /106|6.4679|50.35%|
|2.3.conv2|−0.279296875 /170|10.1345|75.73%|

Prefixes are `up_blocks.`. This confirms substantial input asymmetry after the
pinned block's SiLU. It does not isolate a causal relationship with second-digit
work: range, spatial structure, cell grouping and exact common-bit removal also
matter. At128px the negative minimum remains the same, while positive maxima
and product frequencies differ. Do not fit a fixed per-layer precision rule
from these reused conditions.

## Source spreads and normalization

Every source window/K256 group combines at most32 pixel128 cells. In the256px
run the maximum live exponent spread is3 in all conv1 layers,4 in2.1.conv2,
5 in2.2.conv2 and3 in2.3.conv2. Thus h6 uses the minimum live source exponent;
all source rescaling is exact left shifting. At128px all maxima are at most3.
No right-shifted cells or source changes occur in either selected scope.

Exact trailing-zero normalization still removes common bits. At256px,
2.1.conv1 has26,247 zero-shift,6513 one-bit and8 two-bit rows;2.1.conv2 has22,442,
10,250 and76 respectively. These counts exclude repeated output-panel visits;
multiply by the appropriate panel multiplicity before comparing receiving work.
More common-bit removal does not by itself imply fewer second products.

These observations motivate fixed lower-headroom controls in complete forwards.
If the spread is no greater than h, lowering an unused headroom allowance does
not change the common exponent or the actual code width. Any useful reduction
must affect current values; its added error needs an explicit comparison. This
is not an energy or novelty claim.

## Verification and retained evidence

All48 frozen operators retain4320 partial records and4,521,984 output words;
128px/256px observational repeats preserve prior final bits, quality and all
logical work. Verified output arrays are hardlinked rather than rewritten.
[Complete diagnostics](statistics/2026-12-06-source-statistics/README.md) include
all source-group statistics, layer moments, commands/logs and summary generation.

The existing independent audits recompute final quality and digit multiplicities.
Diagnostic coverage and scalar norm relationships are separately checked; source
histograms are recorded from the established preparation helper rather than
independently rebuilt from unsaved activations. FP64 error diagnostics, moments
and hashing belong to numerical research, not a proposed zero-cost observer.
Fifty-three affected tests pass. No model or full activation is copied/downloaded.
