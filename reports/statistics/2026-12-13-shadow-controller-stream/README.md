# Reproduce the native feedback and recovery experiment

The complete four-file capsule contains `report.json`, `audit.json`,
`events.json` and all26 arrays in `traces.npz`. The full hosted log is retained
losslessly in `hosted.log.gz`. `manifest.json` binds those bytes, all15 executed
source/control/workflow files and the immutable source revision.

Source: `68400aa55043159b185758de80b8de2c54f14275`, tag
`research/shadow-controller-stream-source-20261213`. Hosted
[run49045014497](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49045014497)
and [job150860183687](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49045014497/job/150860183687)
passed12 causal controls,16 existing numerical controls, the complete producer
and independent integer audit. No omitted/failing numerical campaign precedes
this run. The two branches and all six trajectories were fixed before execution.

Use the source tag in an isolated checkout with Python3.12.16 and the owning
NumPy2.5.4 pin from `requirements.txt`. No models, weights or other packages
are required. The hosted workflow limits virtual memory to512MiB and the job
to8min, disables caches/artifacts and fixes numerical worker threads toone.

```sh
python -m unittest discover -s tests -p test_shadow_controller_stream.py -v
python -m unittest discover -s tests -p test_semantic_joins.py -v
python scripts/probe_shadow_controller_stream.py --output results/shadow-controller-stream
python scripts/audit_shadow_controller_stream.py results/shadow-controller-stream
```

All producer inputs, raw/emitted/converted/reconstructed output words, codes,
headers, native statistics, modes, interval endpoints, certificate flags,
query records, serialized recovery snapshots and ledgers are retained. The
integer auditor imports neither producer nor controller/parser. The literal
weights have equal columns: the auditor reuses exact proofs for six distinct
source/recipe pairs and checks every retained column, rather than sampling.
This structure also makes specialized reference implementations possible.

The capsule is15,876bytes; complete compressed log26,440bytes. Local checks
were byte/hash, JSON and NPY-header checks only; numerical execution took
place on the bounded standard hosted CPU. Producer0.30CPU/0.36wall seconds,
45,844KiB peak RSS; independent auditor0.34CPU/0.36wall,44,360KiB. These
verification durations are neither a simulator benchmark nor target-device
latency/energy. The experiment is a literal closed matrix feedback program,
not execution of a neural model or evidence of prevalence in neural networks.
