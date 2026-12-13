# Complete joint mode/data observation evidence

Canonical source `7cbb60ccd646561dfd8bb7df27eefee3ec4b4c26`, immutable tag
`research/quantized-fibre-source-20261213-v2`.
[Run 49091699977](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49091699977)
and [job 151009461875](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49091699977/job/151009461875)
passed eight tests, the complete producer and an independent integer auditor.
Python 3.12.16 standard library only; no models, packages, caches or artifacts.

The 235,378-byte `evidence.zip` preserves eight files, 3,728,365 uncompressed bytes:

- `input.json`: hashes of the unchanged parent archive and manifest, with its source/run.
- `points.json`: decoded outputs, headers and errors for all 5,946 parent source tuples.
- `boxes.csv`: all 53,480 parent interval products, output constancy, budget masks,
  actual selected modes and lossless references to returned data.
- `fibres.json`: the complete 1,073 decoded-output groups, all member indices,
  every unordered distinct pair at weights 1/4, 1/2, 3/4, and lossless output/header RLE.
- `controls.json`: even/asymmetric codebook examples and omitted raw-EMA-state control.
- `oracle.json`: independent point-truth binding and full policy/group-domain metadata.
- `report.json`: seven executed-source hashes, all counts, source revision and scope.
- `audit.json`: independent results, four rejected corruptions and import checks.

The parent is the unchanged [word-interval archive](../2026-12-13-word-interval-envelopes/README.md),
source 40139979, run 49087325805, capsule SHA256
`9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72`.
Its complete source products are referenced rather than copied. Group members
plus the declared pair/weight domain reconstruct every interpolation input;
recorded common outputs reconstruct exact errors by source subtraction.
No numerical record was sampled or replaced by an average.

`hosted.log.gz` retains the full successful job log and original capsule;
`manifest.json` binds all members, seven executed files, log, tag and run/job.
`failures/first` retains the full log/capsule/manifest from
[run 49091552465](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49091552465),
source 8a0ae055e. That producer reached its final aggregate assertion, then
failed because the frozen protocol mis-summed 9,472 + 43,984 + 24 as 53,500.
The unchanged domain contains 53,480 cases. Only the producer/auditor aggregate
assertions changed before the successful second run; neither source tag was rebound.

At the canonical source, reproduce without installing extra packages:

```sh
python -m unittest discover -s tests -p test_quantized_observation_fibres.py -v
python scripts/probe_quantized_observation_fibres.py --output results/quantized-observation-fibres
python scripts/audit_quantized_observation_fibres.py results/quantized-observation-fibres
```

The auditor does not import the candidate, producer, old quantizer helpers,
NumPy or Torch. It uses integer covering inequalities and explicit quotient/
residue/parity rounding, forms every actual policy image, and independently
replays all 277,539 interpolations. The workflow limits virtual memory to 256 MiB
and the job to 8 minutes. Local handling retained bytes and read metadata only.

These are finite checks of a stateless ideal quantizer with one low mode and
identity fallback. They do not execute a general theorem, an ordered multi-mode
extension, a stateful continuation, neural quality, hardware energy or speedup.
