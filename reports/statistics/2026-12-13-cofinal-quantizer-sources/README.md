# Complete critical-grid cofinal-source evidence

Canonical source `8b52fb5825af4a208792bb1a2cee270605e1c0e9`, immutable tag
`research/cofinal-source-20261213-v2`.
[Run 49098166975](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49098166975)
and [job 151029886564](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49098166975/job/151029886564)
passed eight tests and the independent integer auditor. The
[first failed auditor attempt](failures/first/README.md) remains complete.

The unchanged [parent native-word domain](../2026-12-13-word-interval-envelopes/README.md)
supplies all 9,472 scalar intervals and 187,840 admitted word occurrences.
Fixed budgets per interval produce 38,808 reductions and 796,142 complete
word-to-representative bindings. Every reduction retains one or two points;
5,138 retain two. There are 22,678 scalar-unsafe poison cases, 16,091 scalar-safe
cases and 39 zero cases. Counts refer to this designed finite domain, not
neural-network prevalence.

`evidence.zip` is 294,206 bytes and retains eight complete files:

- `inputs.json`: parent archive/manifest byte bindings, source relation and all
  184 interned format/code-bound/tolerance types.
- `signatures.json`: 7,242 native point signatures, aligned to complete parent
  word lists for each query type; covering exponent, first failing grid and
  actual scalar error are retained.
- `reductions.csv`: every parent row/budget, selected word indices, replacement
  for every original word, critical grid, cover, ordered peak-query references
  and binary-search comparison count.
- `queries.json`: all 2,865 distinct acquired native peak queries, their interval,
  grid, admitted witness and error. The reductions retain all 162,473 calls in
  order, including repeated calls and 80,688 search comparisons.
- `controls.json`: full precision-margin and sparse-source counter-controls,
  rejection flags and explicit BF16 three-word witnesses.
- `oracle.json`: independent method, counts and literal peak-word visits.
- `report.json`: revision, eight executed-file hashes, counts and claim limits.
- `audit.json`: independent result, four corruption rejections and import checks.

The auditor traverses admitted integer-quantum words and uses explicit
quotient/residue/parity rounding. It checks every point signature, primitive
maximum, full ordered acquisition trace, retained witness and replacement.
It imports no candidate, producer, old quantizer helper, NumPy or Torch.
The removed-witness, changed-first-failure, unattained-peak and changed-source-
relation corruptions are rejected.

At the canonical source, reproduce using Python 3.12.16 standard library:

```sh
python -m unittest discover -s tests -p test_cofinal_quantizer_sources.py -v
python scripts/probe_cofinal_quantizer_sources.py --output results/cofinal-quantizer-sources
python scripts/audit_cofinal_quantizer_sources.py results/cofinal-quantizer-sources
```

The hosted workflow limits virtual memory to 256 MiB and the job to eight
minutes. Tests/producer/auditor limits are respectively 45/120/150 CPU seconds
and 60/135/165 wall seconds. No packages, models, caches or artifacts are used.
`hosted.log.gz` retains the full log/capsule. `manifest.json` binds all members,
eight executed sources, log, tag, run and job. Local handling is byte/metadata
only; these verification resources are not device performance or energy.

The finite gate checks the declared fixed-query construction, not a universal
proof, a global optimisation solver, decoded-data preservation, feedback,
finite decoder semantics, neural quality or practical acquisition benefit.
