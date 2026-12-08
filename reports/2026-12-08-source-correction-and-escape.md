# Fixed-grid repair and escape storage: weak source-only gates

Sparse correction of clipped A8 codes does not offer a useful cheap path in
this sampled scope. At a four-coordinate cap, the concrete formats select no
source rows. At an eight-coordinate cap, one of 480 rows saves 32 source bytes
but requests 2,048 weight-row bytes and 32 vector correction operations.
This compares different edges; their energy prices remain unknown.

## Scope and fixed-grid correction

Reuse three saved operator captures with prepared packing-eligible complex
orbits: ten orbits per operator and all sixteen captured regions, giving 480
source rows per encoding control. The original source8 guard and the stronger
component8 guard are separate controls. Each shared source has two weight
component consumers in every output panel. Weights and receiving products are
not loaded or executed in this gate; existing hash-bound preparation supplies
the mode/support facts.

Clip the original A8 integers to the signed A4 or A6 range on the **same scale**.
Retain sparse integer differences for scalar-times-weight-row corrections
before original scaling. This established decomposition could preserve the
original encoded operator exactly; this experiment checks degree and cost,
not an implemented receiver or new algorithm.

Compare compact RAW source codes with a projected format containing a 4-byte
header, narrow body, and 2-byte index/residual records. Align complete packets
to 32 or 64 bytes. Caps 1, 2, 4 and 8 and cohort sizes 4, 16 and 64 are kept.
The saved sample has sixteen rows; a larger cohort setting supplies no extra
observations. Already-zero rows would be excluded from a storage gain; all
measured source rows here are active.

One correction reads a physical 128-byte W8 row for each component/output-panel
consumer and performs two 128-lane multiply/add operations. Compare uncached
reads, a whole-cohort unique-row lower bound and a finite four-row LRU. The
latter reserves 512 bytes and resets across weight contexts/cohorts.

At 32-byte alignment, current8/A6/cap8 admits just the one row above. Cache
reuse does not reduce its eight distinct row reads. At 64-byte alignment,
neither control selects a concrete packet. Even without alignment and extra
headers, current8/A6/cap8 saves only 92 bytes while its unique-row lower bound
requests 61,440 weight bytes. Component8 saves 20 bytes versus 43,008 weight
bytes. These optimistic cases are not deployed formats.

This rejects the tested lossless fixed-grid route as a promising immediate
storage optimization. It does **not** reject methods that change the inlier
scale, preserve a fixed number of original-value outliers or accept error.
Those are different quality/cost comparisons. Fixed array arguments and returns
are unchanged; smaller values alone do not prove multiplier gating savings.

## Escape literals instead of weight-row correction

A second, histogram-only screen uses a known escape-symbol representation:
in-range integers occupy a signed b-bit symbol; its unused most-negative symbol
marks an original 8-bit literal. Decode back to the original A8 values **before**
ordinary matrix computation. This needs no weight-row corrections.

For each fixed format, choose compressed or RAW independently per row. The
projection charges a 4-byte compressed-row header and 32/64-byte alignment.
Additional RAW mode signaling, decoder, indexing and bank costs remain unpriced,
so these are optimistic storage opportunities, not implemented traffic savings.

| Source control / format | Alignment | Original bytes | Projected bytes |
|---|---:|---:|---:|
| current8 / ESC6 | 32 | 61,440 | 60,224 |
| component8 / ESC6 | 32 | 61,440 | 61,184 |
| Either / ESC4 | 32 | 61,440 | 61,408 |
| Either / ESC4 or ESC6 | 64 | 61,440 | 61,440 |

The best fixed-format storage saving is 1.98% before the remaining costs. A
joint per-row minimum across ESC4/ESC6 cannot be recovered from marginal degree
histograms and is not asserted. This is another weak route in this scope.

Only the derived integer-code cache is considered. Original activations and
other vector-unit consumers are not removed. The matrix interface still takes
256 bytes and returns 128 FP32 values; encoded capacity differs from physical
read traffic and achieved throughput.

[Complete statistics, source and provenance](statistics/2026-12-08-source-correction-and-escape/README.md)
retain every case and both cache bounds. The source gate peaks at 665,612,288
bytes and the histogram calculation at 35,926,016; both have zero memory
high/max/OOM events under the standard 3 GiB cap. No model or output arrays
were downloaded or archived.
