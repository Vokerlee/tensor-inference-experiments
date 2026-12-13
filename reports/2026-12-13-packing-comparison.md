# Native reconstruction, record bytes and aliased feeder comparisons

**Status:** frozen falsification passed on the first attempt at
`a7449e5c5f55ff4291db5eee5917ade042d9e12c`, tag
`research/packing-comparison-source-20261213`;
[run49111924367](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49111924367).
This verifies the declared source/record/compiler cases, not a practical
inference optimisation or a new general graph solver.

## Numerical and record contracts

A source cell contains one BF16 value63.5 or63.75 and fixed fillers. The low
trial uses upward normal FP32 `M/127` after binary64 division, RN32 division,
integer RNE, RN32 reconstruction and BF16 conversion. Its guard requires
bitwise BF16 reconstruction; failed groups retain the original BF16 data.
This exact-data query differs from a permitted nonzero quantisation error.

With fillers ofone, a single cell fails exactly in its high phase, and a pair
fails if either phase ishigh. With zero fillers, both single-cell phases pass,
while a pair fails exactly when its phases differ. All24 single/ordered-pair
cases for logical cell sizes128/256 were checked with actual word lists.
Both final low/identity paths reconstruct the original BF16 words.

The proposed record has a16-byte `<Bf11x` header: mode, FP32 scale and reserved
zeros. Payload is signed INT8 for low or original BF16 for identity. Record
sizes are exact byte counts and multiplesof16. This is a declared storage ABI,
not an existing hardware instruction or a memory-service/timing model.
Base256/merged512 matches existing symmetric8 GROUP LENGTHS; single128 remains
an analytical extension. The original NumPy provider was not imported.

Let c be logical values per cell and H=16 header bytes. For a merged pair
relative to two single records, the cost difference is
`c * XOR - H` with one fillers, or `2c * XOR - H` with zero fillers.
For two fixed plans with equal occurrence coverage, their contrast is therefore
a known header offset plus a signed sum of pair disagreements. Parallel source
occurrences must be aggregated, preserving their shared phase variables.

## Source identity and complete frozen results

The candidate uses unchanged `finite_window_feeder.Geometry` for valid3x3,
tile1, reduction requests. Its previous word/header/service model is not used
for record costs. The independent auditor instead enumerates NHWC scalar
indices, checks every logical/native cell identity and every tail, then derives
contrast coefficients from the serialized native local records.

| Check | Result |
|---|---:|
| Unit tests | 8 passed |
| Frozen geometries / source occurrences | 10 / 599 |
| Native local cases, all declared phase combinations | 24 |
| Compiled comparisons | 60 |
| Full point profiles | 420 |
| Per-occurrence profiles retained and checked | 25,158 |
| Geometries with disjoint pair quotient | 5 |
| Comparisons with attaining lower / upper witnesses | 60 / 60 |
| Corrupted records independently rejected | 4 |

All frozen policies had witnesses for both independent pair bounds. This
does not establish that arbitrary policies or every shared graph have those
witnesses. The point controls do not enumerate all global source assignments.
The24 local cases are complete for their declared phase vectors; the compiler's
sound pair bounds and endpoint witnesses are checked separately.

For even C/c, every tap starts on an aligned pair and no pair crosses taps.
Repeated windows therefore refer to disjoint source pair types; their exact
contrast extrema follow by independent two-bit optimisation. Other disjoint
cases can occur incidentally. For c=C=128, the inspected offsets also map to
a square grid via `(x,y) -> (x+2y,y)`; no3D hardness claim is tested here.
Dense/group1, full cells and unchanged pair alignment are essential. Grouped
or depthwise convolution, channel tails, padding, offsets and Winograd layouts
require different source maps.

## Reproduction, resources and limits

At the immutable tag with pinned Python3.12.16 and the sparse workflow files:

```sh
python -m unittest discover -s tests -p test_packing_comparison.py -v
python scripts/probe_packing_comparison.py --output results/packing-comparison
python scripts/audit_packing_comparison.py results/packing-comparison
```

The output directory must be fresh. No extra Python packages are required.
The [complete evidence](statistics/2026-12-13-packing-comparison/README.md)
retains all native/compiled/profile rows, source hashes and the full hosted log.
Tests/producer/auditor used0.07/0.24/0.54CPU seconds,1.01/0.48/0.65wall seconds
and17,352/35,600/29,608KiB maximum RSS. These are verification resources,
not device or simulator performance. Local work did no numerical execution.

No source-pattern frequency, reference-bound acquisition saving, neural quality,
integer-MAC support or physical energy is established. Source intervals and
alias identities are supplied contracts; a real reference provider is paid work.
The constructed source also admits specialised lossless encodings and cheap
selector arithmetic; these remain legitimate strong competitors. Generic
graph-cut/Ising methods already exist. A useful simulator-comparison method
must additionally justify its numerical source relation, complete reference
cost and the actual hardware/storage interface.
