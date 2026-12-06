# Fixed-scale compatible weights: rounding headroom is nearly exhausted

Spatial lattice decoding improves the prior compatible INT8 weight control
slightly. An independent exact rational audit shows that further coefficient
search at these same scales has negligible headroom on this sample. The main
remaining choices are representation/scales and execution costs, rather than a
more elaborate nearest-point search. No inference-quality or energy gain follows.

## Known mathematical construction

For standard F2 weight matrix G=G2/2, integer spatial Q has integer G Q G^T
exactly when every row/column sum is even and the total is divisible by4.
Enumerating every3×3 residue matrix modulo4 verifies this equivalence:
4096 of262144 residues satisfy it. There are16 even-margin binary parity
patterns. For each pattern, Q=P+2z reduces the remaining total constraint to
one parity condition on the sum of z. These are translated/scaled D9 lattices.

Nearest rounding plus one parity correction and coset enumeration are established
methods: [Conway–Sloane1982,Algorithms2–3](https://neilsloane.com/doc/Me83.pdf).
The experiment applies them to this filter constraint; it does not claim a new
nearest-point theorem. The transformed symmetric INT8 box is an additional
constraint. Try valid candidates and retain the prior valid controlled-rounding
fallback whenever it is better. The finite bounded search is not guaranteed
globally optimal in general.

## Matched static comparison

Reuse the exact24576 old sampled filters from24 pinned BF16 SANA layers, with
the same complete O/K256 range preparation, steps and fallback identities.
No activation data, calibration or retraining enters weight preparation.

| Control or bound | Sample-pooled impulse-operator relative L2 |
|---|---:|
| Ordinary spatial INT8, parent control | 0.01396994453 |
| Independent coordinate-scale transformed INT8, parent | 0.01516097714 |
| Previous compatible controlled rounding | 0.01940731673 |
| Spatial-coset candidate with valid fallback | 0.01929257140 |
| Exact unbounded lattice lower bound at the same steps | 0.01929256025 |

The candidate strictly improves1890 filters and retains22686 fallbacks.
All new kernels remain compatible and within the transformed INT8 range.
The total coefficient/impulse SSE falls from0.7836047243 to0.7743660262,
about1.18%. These values weight the fixed sample, not the complete execution
or current activation distribution; they are not final-network error estimates.

## Independent certificate and practical implication

The checker constructs parity patterns from four free bits, uses exact rational
targets and integer squared-distance numerators, and computes each unbounded
coset minimum without importing the preparation implementation. It verifies
every saved kernel, no-worse error than the old fallback, compatibility and
reported per-filter errors. Six affected tests include independent small-box
searches, nonbinary FP32 steps and the full residue enumeration.

24575 of24576 candidates attain the exact unbounded minimum while also meeting
the INT8 box. Such a feasible point attains the bounded minimum as well. The
aggregate unbounded lower-bound SSE is0.7743651309. Thus even a perfect bounded
coefficient solver at these fixed scales cannot materially close the gap to the
strong parent controls on this sample. This does not rule out different scales,
formats, grouping, data-sensitive objectives or different neural networks.

Keep this as a fixed-representation numerical control and a way to rule out an
unproductive tuning direction. Its static preparation is not a lightweight live
activation policy. The existing common-operator exactness tests remain useful;
current activation quality, whole-network behavior and actual memory/compute
costs still require their own gates. Do not equate coefficient SSE with receiving
error, or logical vector counts with energy.

The [complete evidence](statistics/2026-12-06-spatial-lattice-weights/README.md)
preserves all codes, per-filter errors/gaps, parent hashes and successful bounded
CPU process records. No downloads or large output/checkpoint copies were made.

## Reproduction

With existing cached inputs/weights, at source53320c44:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_lattice_weights.py --parent results/compatible-filter-screen-20261206/report.json --output results/spatial-lattice-screen-20261206
```

At sourcececdc182:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_spatial_lattice_weights.py --source results/spatial-lattice-screen-20261206/report.json --output results/spatial-lattice-audit-20261206
```

Use fresh destinations and the recorded process limits. The published parent
screen remains the source of all earlier control points, not a new replication
of those controls in this campaign.
