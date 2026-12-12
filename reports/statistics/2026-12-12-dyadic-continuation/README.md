# Complete finite dyadic-continuation evidence

[Successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49024770580),
job150794599575, source `8cebbe44c816ca7705fe3ff7586e397e1e89fedb`.
Immutable tag: `research/dyadic-continuation-source-20261212`.
Eleven tests passed. No models, weights or neural inputs were acquired.

`evidence.zip` contains exactly `report.json`, `audit.json` and `states.bin`.
The manifest records all member sizes/hashes and the complete log hash.
`hosted.log.gz` preserves the full job log, including commands, dependency
version, source hashes, resource measurements and the capsule itself.

`states.bin` retains all65,533 canonical sources as33-byte little-endian rows:

| Field | Encoding |
|---|---|
| Odd magnitude M; zero uses0 | uint8 |
| Binary exponent k | int16 |
| Sign; zero uses0 | int8 |
| Initial nearest code n | int8 |
| Continuation bit b | uint8 |
| Unclipped query codes, h0..8 | 9 × int8 |
| Unclipped updated codes, h0..8 | 9 × int8 |
| Updated bits, h0..8 | 9 × uint8 |

The struct layout is `<BhbbB9b9b9B`. Order is numericalzero first, then odd
M1..255, k−255..6, negative/positive, keeping |M·2^k|≤127. These normalized
ratios form a **superset** of the declared BF16/current-POT combinations;
they are not a measured activation distribution.

All589,797 unclipped output integers and all updated states are stored.
The1,769,391 clipped codes at bounds1/7/127 regenerate from the stored
unclipped codes. The2,948,985 further queries after updates regenerate
from the stored update states; these additional arrays are not duplicated.
Ordinary double-rounding baselines regenerate from n. An independent
Fraction auditor replayed the complete source/query/update family, with
no imports of the producer's rounding or continuation algorithms.

The report also retains the complete257-source BF16 lower certificate,
arbitrary-scale and clipped-overwrite failures, and four anchor/mixing
fixtures checked against the existing POT source encoder. Source and
reconstruction words, codes, exponents, retained bits and sums are kept.
That encoder's network acquisition functions were not called.

Reproduction is defined by the immutable source workflow
`.github/workflows/dyadic-continuation.yml`: it runs the tests, producer and
independent auditor with the owning NumPy pin, unchanged512MiB/180CPU200wall
limits and an8-minute job cap. No caches, artifacts or paid runner are used.
Nothing numerical was run locally during preservation.

This verifies an exact scalar-state prototype and its explicit finite menu.
The evidence table stores fields separately; it is not an implemented packed
9-bit memory format. No SRAM/ISA speed, energy, full-network quality, universal
real-input transform theorem or whole-block partition theorem is verified.
