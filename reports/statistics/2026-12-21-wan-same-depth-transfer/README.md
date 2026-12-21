# Independent Wan clips with the same cache-depth descriptor

The [cache-phase comparison](../2026-12-20-wan-cache-phase-formats/README.md)
had one held input per full site-and-depth key. Reuse the
[original same-site conflict](../2026-12-20-wan-observer-value/README.md)
at layer 14, temporal pair zero and spatial position zero.
Compare calls 60 and 94 independently across the
[development bear clip](../2026-12-01-wan-temporal-controls/)
and the [vtest clip](../2026-12-01-wan-heldout-baselines/).
Calls 60 and 94 give cache depths one and two, respectively.
The two inputs within each call share the model checkpoint,
kernel geometry, raw and cache extents and receiving site.
Their RGB input and sampled activation hashes differ.

The test freezes the eight masks of the layer 14 comparison,
the same prepared W8 coefficient file, the finite accumulation
order and the same receiver metrics. It reproduces both original
vtest cases before testing the bear input. A controller
using the early token pays the inherited 32 B reservation
and one-tick latch; the common static mask pays neither.
For each paired key and contract, set the common target to
the slower of the two fastest legal choices on the **paid**
oracle calendar. The discriminator is whether the uncharged
static action intersection at that target is empty. The
earlier 117-tick example compared different depths on one
clip and is not retrospectively selected as this test's
common target.

| Depth | Exact receiver contract | Best common fixed ticks | Paid oracle vtest / bear | Common target | Common mask at target |
|---:|---|---:|---:|---:|---|
| 1 | Local 1/256 | 121 | 112 / 121 | 121 | Wide |
| 1 | All three at 1/32 | 117 | 117 / 109 | 117 | Four narrow packets |
| 2 | Local 1/256 | 121 | 117 / 121 | 121 | Wide |
| 2 | All three at 1/32 | 121 | 120 / 121 | 121 | Wide |

In each case the fastest common plan reaches the paid oracle's
common worst deadline. This pilot therefore does not witness
a deficit that would require another observation to meet
the declared common deadline at this site. In every row the
best common plan is nevertheless slower than the faster
individual choice. The observation question has a different
answer if the objective is to match both individual
deadlines or reduce mean time. A selector for that objective
still needs a lawful observation and any additional costs.

For reproduction, run:

```sh
python3 -B scripts/check_wan_same_depth_transfer.py --output /tmp/wan-same-depth-transfer.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50808616266)
at `fb3dca7f88a434f25c25be8e17e5873175971ed7` emitted
[result.json](result.json) with checked source and weight
digests and the per-input admissible masks. The two clips,
one preselected site and inherited finite menu are the
scope of the test. The results are model ticks and
diagnostic layer/readout limits. They provide no
measurement of hardware cycles or video-level quality.
