# Sampled native attention: probability mass and transferred error

Two complete reports preserve one reused image at256/512px, four query rows per
head across twelve DINOv3 blocks (144 head cases), raw P/V arrays, all products,
masses, native descriptors and source provenance. Numerical capture producer:
`16f7c914016a3e0f9657247ea00246a3741f6dda`; grouping replay producer:
`850102c75ea1bfb907b2167a163c502a21a68317`. Both were clean/public at execution.

The initial53bd1b45 run stopped during relative-path recording after producing
its256px container. Its failure log is retained. Every array in that incomplete
container equals the corrected capture; it is not counted as another image/run.

Replay checks1152 old products exactly and1,114,560 prefix codes against an
independent sequential carry. It varies K64/K256/whole-key grouping on the same
native trajectories. FP8 conversion reuses the previously checked table decoder;
there is no claim of an independently reimplemented FP8 pipeline here.

Reproduce using the pinned modern-model dependencies and already-cached weights
and image; no model/data download is performed:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/probe_attention_probability_rounding.py --image /path/to/n03394916_38471.JPEG --output results/attention-mass-replay-capture
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/replay_attention_probability_rounding.py --parent results/attention-mass-replay-capture/report.json --output results/attention-mass-replay-groups
```

The image hash, checkpoint revision, preprocessing, source hashes and all array
hashes remain in the reports. `index.json`/`evidence.json` verify deterministic
compressed JSON and byte attachments. The archive helper can restore both.
Completed local raw/archived attachments share storage to avoid redundant copies.

These are sampled local FP64 diagnostic products from unchanged native CPU
forwards, not full-policy network trajectories, task accuracy or target timing/
energy measurements. Prefix feedback and centering are known controls.
