# Reproduce the directed native feedback rejoin

The complete three-file `evidence.zip` contains `report.json`, `audit.json`
and all47 arrays in `traces.npz`. The full hosted log is retained losslessly
in `hosted.log.gz`. `manifest.json` binds those bytes and all14 executed
source/control/workflow files to the immutable source revision.

Source: `6704e42d32a3d99e546411c95f6c8b0e53b75c28`, tag
`research/relational-rejoin-source-20261213`. Hosted
[run49047492926](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49047492926)
and [job150868325368](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49047492926/job/150868325368)
passed9 new controls,16 existing numerical controls, the complete producer
and independent integer audit. The programme, recipes and expected comparison
were fixed before execution; no failed numerical campaign preceded this run.

Use the source tag in an isolated checkout with Python3.12.16 and the owning
NumPy2.5.4 pin in `requirements.txt`. No models, weights or other packages
are required. The hosted workflow bounds virtual memory to512MiB and the job
to8min, disables cache/artifacts and fixes numerical worker threads toone.

```sh
python -m unittest discover -s tests -p test_relational_rejoin.py -v
python -m unittest discover -s tests -p test_semantic_joins.py -v
python scripts/probe_relational_rejoin.py --output results/relational-rejoin
python scripts/audit_relational_rejoin.py results/relational-rejoin
```

All four actual-feedback histories and every active input/output box, native
state range, possible mode, accumulated low-mode count, directed/symmetric
endpoint, code/header endpoint and source-bound field are retained. The
integer auditor imports no producer, bound routine or controller. Literal
column groups allow nine exact native pair proof reuses while every retained
column is checked. Source quantities are verified sound, without claiming
that their conservative stored fields are minimal. This is a fixed matrix
programme, not a neural workload or evidence of neural prevalence.

The capsule is5,569bytes; full compressed log16,962bytes. Local checks used
only bytes/hashes, JSON and NPY headers, with no numerical payload execution.
Hosted producer0.17CPU/0.20wall seconds and43,188KiB peak RSS; independent
auditor0.19CPU/0.20wall and40,852KiB. These are verification durations,
not optimized-simulator performance or target-device latency/energy.
