# Complete adaptive-quantizer error-envelope evidence

Canonical source: `c7137ec53474f8a9f6fcc505218cce44154c07a1`.
Immutable tag: `research/quantizer-error-envelope-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49075556384),
job150958645337: success on the first frozen run. Python3.12.16; standard library only.

- `evidence.zip`: all seven complete JSON members, including source profiles,
  predictions, minimum witnesses, source-model controls, resource plans,
  the independently generated interval oracle and audit metadata.
- `hosted.log.gz`: complete hosted job log, tests, resource use and encoded capsule.
- `manifest.json`: exact source, log, archive and member hashes; coverage inventory.

Eight semantic tests passed. The independent auditor checked144 prescribed main
cases plus the even-q and open-supremum controls, and136 local packet cases in
eight relaxed resource examples. Its282 bound oracle records retain817 covering
scale rectangles and3,334 strict-anchor branches. Empty branches, endpoint
openness and omitted finer-scale tail bounds are retained explicitly. Unchanged
coordinate intervals are shared within each rectangle; no prescribed case was
dropped. Finite grid centers and midpoints are determined by retained q, scale
and index, rather than duplicated in every branch.

All four deliberate corruptions were rejected: changed guard word, false extremum,
wrong strict-anchor binding and changed correlated-family optimal count. The
auditor imported neither quantizer implementation, producer nor earlier oracle.
It enumerated finite grid centers, midpoints and interval endpoints; it did not
generate its expected extrema using the proposed envelope identities.

The source-model controls retain the complete single admissible BF16 alternative,
66 nonuniform-radius finite alternatives and both correlated source states with
all legal packet tilings. Continuous-box identities, finite-source extrema and
adaptive versus universally fixed resource plans are separate claims.

The seven-member capsule occupies73,282 bytes, SHA256
`262185c9583aaad461218cf4fd9678e44738dd179a179788a6948f1a0c6a3eb0`.
Its complete uncompressed members total1,801,367 bytes, within the unchanged8MiB
small-log limit. All seven executed source files are bound to the canonical revision.

Maximum hosted resident memory:17,388KiB tests,23,580KiB producer,33,928KiB auditor.
User/system CPU seconds:0.07/0.01,0.14/0.02 and0.85/0.01 respectively; wall times
0.17s,0.17s and0.87s. These are verification resources, not accelerator timing.
No numerical replay, package installation, model download or build ran locally.
The results do not establish target energy, native integer ISA, neural task quality,
general proof execution or scientific novelty.
