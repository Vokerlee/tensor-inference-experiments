# Complete numerical resource-topology evidence

Canonical source `89a1abe4f4bf352a6e80cf78db5219a114399dbc`, immutable tag
`research/resource-topology-source-20261213`.
[Run 49094580985](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49094580985)
and [job 151018536935](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49094580985/job/151018536935)
passed eight tests and the independent integer auditor on the first attempt.
Python 3.12.16 standard library only; no models, packages, caches or artifacts.

The 61,098-byte `evidence.zip` retains eight files, 1,045,403 uncompressed bytes:

- `inputs.json`: complete source alphabet, BF16 words and brackets, all 81 four-coordinate
  states, 15 scopes, quantizer/tolerance and declared target prices.
- `actions.json`: all 108 graph-action encodings and 1,215 subset encodings,
  including actual inputs, headers, decoded outputs, errors and fallback bits.
- `graphs.json`: every labelled simple graph on one through four vertices,
  every admitted source, every binary cut, complete action references, fallback
  masks/counts, comparison differences, maxima and real-hull counts.
- `laminar.csv`: every one of the 832 laminar subfamilies among all 32,768
  candidates; possible/minimal failure masks, spliced witness and all 81 costs.
- `controls.json`: precision inversion, correlated versus Cartesian sources,
  shared versus cloned window coordinates, and the excluded real midpoint.
- `oracle.json`: independent integer-replay method and complete domain bindings.
- `report.json`: source revision, eight executed-file hashes, counts and claim limits.
- `audit.json`: independent counts, four rejected corruptions and import checks.

Repeated numerical actions are referenced by exact indices. Each laminar cost
is retained as one hexadecimal digit because the maximum is 15; all 67,392
source/family costs remain recoverable. No output was sampled or averaged.
`hosted.log.gz` retains the full job log and original capsule; `manifest.json`
binds every member, executed source, log, tag, run and job.

At the canonical source, reproduce without installing extra packages:

```sh
python -m unittest discover -s tests -p test_quantized_resource_topology.py -v
python scripts/probe_quantized_resource_topology.py --output results/quantized-resource-topology
python scripts/audit_quantized_resource_topology.py results/quantized-resource-topology
```

The independent auditor uses integer covering inequalities, quotient/residue/
parity rounding and explicit BF16/binary32 word decoding. It imports no candidate,
producer, old quantizer helper, NumPy or Torch. It independently enumerates every
graph/source/cut and every laminar family, including the empty cases.

The workflow bounds virtual memory to 256 MiB and the job to eight minutes.
Local handling retained bytes and read metadata only. Verification timing is
not target timing or energy. A finite audit does not prove general complexity
results, universal grouping characterizations, useful bound-acquisition cost,
network quality or a hardware speedup.
