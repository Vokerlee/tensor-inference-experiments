# A compiler control for the volume return queue

[Group](../../guide/topics/convolution.md) · [Contiguous baseline](../2026-12-24-volume-return-layout/README.md) · [Layout control](../2026-12-24-window-layout-menu/README.md)

## Decision

Keeping a weight panel contiguous overstates the spatial queue needed
by a compiler with a choice of resident panels. Compare the same 512
tiles, uniform code and common integer inverse. No column is recomputed.
Remove the common output latency when counting the issue interval.

| Weight contexts | Can the two lanes use different results? | Pending vectors | Payload | Peak pending writes | Frames using two results | Shortest hold |
|---:|:---:|---:|---:|---:|---:|---:|
| 2 | yes | 72 | 36 KiB | 576 | 4928 | 384 |
| 2 | no | 96 | 48 KiB | 768 | 0 | 384 |
| 3 | yes | 1 | 512 B | 5 | 6144 | 512 |

All three programs take 81920 issue and load frames. Each performs 32768
two-frame issues and 64 loads of 256 frames, with 110592 distinct
destination updates. The previous contiguous schedule holds 256 vectors.
A third 64 KiB weight context costs more payload storage than the entire
36 KiB queue. The cheapest option depends on the paths into those stores.

## Verification

The [calendar](../../../scripts/check_interleaved_return.py) derives bank
sets from the integer inverse. It verifies every bank, source, tile and
plane at the frame of service. A panel must be exhausted before reuse
of its slot. The last use must precede overwrite by at least 384 frames.
The program explicitly orders the two frames for each product and
requires the queue to be empty at pair or triple boundaries.

The predicted pending vector counts 72, 96 and 1 were stated in
[the check request](https://github.com/Vokerlee/tensor-inference-experiments/pull/4876)
and asserted in the pushed source before the run. The event check verifies
attainment. It does not derive optimality by a search over schedules.

```sh
python3 -B scripts/check_interleaved_return.py --output result.json
```

[Hosted CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51495688013) · [Counters](result.json).
Python standard library. SHA-256
`bec6661b2d9325f67ca5471f93ef4067b76c0f3dd38b1c6a8434ae63557ba88e`.

## Limits

Pending vectors count unfinished ordinary returns after the service
interval of an arrival, excluding its current input register. Head
registers, bypass, tags, crossbar, buffer access bandwidth and common
pipeline latency are not priced as bytes. Immediate service on every
individual arrival is a stricter deadline. One weight load per panel,
prepacked operands, full issue cadence and a fixed post-use hold are
assumptions. There is no layer latency or energy measurement here.
The event trace uses a common code only.
