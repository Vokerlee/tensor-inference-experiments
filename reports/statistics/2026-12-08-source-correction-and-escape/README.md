# Source correction and escape gates

[Index and hashes](index.json) retain the complete [fixed-grid correction gate](results/packed-source-sparse-correction-gate-private-20261208/report.json.gz)
and [histogram-derived escape projection](results/source-escape-histogram-gate-private-20261208/report.json.gz).
[Evidence](evidence.json) separates recorded source/prototype hashes and resources.

[Correction prototype](source/packed-source-sparse-correction-gate-private-20261208.py)
records its own hash before execution. The [histogram helper](source/source-escape-histogram-gate-private-20261208.py)
is supplementary preserved source; its script hash was not recorded at execution.
Its complete projected counts were independently rebuilt before archiving.
Dependencies were clean at `fe509929`; prototypes are exploratory, not production codecs.

[Interpretation](../../2026-12-08-source-correction-and-escape.md).
Archive integrity can be checked with `scripts/archive_statistics.py --verify`.
