# DINOv3 short-reduction shape and port-bound profile

All three meta-executed resolution profiles, Q/K/V shapes, source hashes and
stdout are retained. The public producer is commit
`0e9c5e806495dd448b02f39114746f36fd48f323`. No numerical weights, new images,
GPU execution, physical cycles or energy were measured. The 256px complete
geometry matches the earlier immutable profile exactly; an independent private
screen agrees with every shape, MAC inventory and packed issue count.

Reproduce from the experiments root with its pinned modern-model dependencies
and the already-cached pinned DINOv3 configuration:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/profile_short_reduction_scope.py --output results/short-reduction-port-scope-replay
```

`index.json` and `evidence.json` record compressed-payload and attachment hashes.
Use `scripts/archive_selective_reference_evidence.py` for verification/restoration.
The profile requires an offline cache and performs no download. Narrow result
formats and independent reduction segments are hypothetical hardware changes;
reported MAC-proportional illustrations do not predict target speed or energy.
