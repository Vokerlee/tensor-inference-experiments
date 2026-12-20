# A cache-depth hint for the Wan same-site format split

The [same-site comparison](../2026-12-20-wan-observer-value/README.md)
found two archived calls for which compile-time layer and position
do not select a common precision plan that reaches the earlier deadline.
The paired calls also differ in a causal input descriptor. The archived
Wan convolution has one cached frame in calls 60, 63 and 64, and
two in calls 94, 97 and 98. The controller knows this depth when
selecting the convolution schedule. This experiment tests how much
the extra descriptor buys before considering activation measurements.

## Held comparison

Use the same six calls at layers 14, 17 and 18, the archived W8
weights, both temporal pairs and all eight archived positions.
Recompute the original suffix choices with the same ordered finite
arithmetic. Check the original two positions against the prior
numerical records. Use those two positions for calibration and the
six other positions for testing. The held cases enlarge the sampled
positions, not the set of calls or videos.

Calibrate a fixed mask per temporal pair. For the hint version
also key by the number of cached frames. Run within each layer
and with one layer held out of calibration. No rule takes the
call number, spatial sample ID, realized output error or a future
activations statistic. A mask must satisfy all calibration
cases in its table entry. The local allowance is 1/256.
The second contract requires the local, ReLU sum and ReLU
difference receivers to pass at 1/32, as in the paired audit.
The strongest retrospective phase-blind control may specialize
by held site and intersect both calls' admissible plans. The
per-input oracle may choose from all tested masks.

Keep the published activation arena and BF16 fallback. Price a
32-byte descriptor reservation and one tick for latching the hint.
Price a late variant where the same bit waits for the first matrix
output to be delivered. A narrow packet already issued by the
gate remains wide. Hold the original transfer, arithmetic and
receiver costs. Timings are summed over independent model
calendars. Mark any quality violation explicitly. A numerically
failing table does not qualify as a speedup, and a failure on the
held set cannot be repaired with an oracle fallback.

## Results

The replay matches 24 previous cases and adds 72 held cases
at 36 paired sites. The original conflict distinguishes two
values of a field already known to the controller. It remains
a conflict for a schedule that ignores that field. On the
held sites, for both contracts, the fastest common mask
always meets the slower of the two per-input optimum times.
There are still cases with a faster individual choice.

| Held policy | Local summed ticks | Local violations / 72 | All three summed ticks | All three violations / 72 |
|---|---:|---:|---:|---:|
| Retrospective static per site | 8,436 | 0 | 8,510 | 0 |
| Per-input oracle with hint latch | 8,335 | 0 | 8,405 | 0 |
| Within-layer table, depth ignored | 8,484 | 12 | 8,616 | 8 |
| Within-layer table, depth used | 8,370 | 25 | 8,520 | 13 |
| Held-layer table, depth ignored | 8,628 | 8 | 8,688 | 2 |
| Held-layer table, depth used | 8,562 | 14 | 8,610 | 9 |

The early and late hint tables choose identical masks and
complete at the same times. The chosen suffixes are still
mutable at both latch points. The existing metadata has
enough time to arrive. It does not carry enough information
for these tables to retain the observed numerical contracts.
Splitting a small calibration set by depth gives more aggressive
choices and increases the held violation count. The paid oracle
retains a 101- or 105-tick margin in the sum of 72 cases.
That margin uses the actual output errors and cannot be
credited to the compiled hint.

The early descriptor can disambiguate the original two calls
without inspecting activations. It does not establish a
deployable format rule from the sampled positions. The held
comparison separates the value of an early hint from its
predictive value for the downstream contract. It still uses
three selected layers, one clip, and modeled local receivers.

## Reproduction

[The hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50664422521)
used `snapshot/wan-cache-phase-formats-20261220` at
`b91a1bd9129729b929bf01a08ee5c5dd6745110a`.
[Archived outputs](result.json.gz) include exact held metrics,
input digests, table predictions and timings.

```sh
for layer in 14 17 18; do
    python3 scripts/check_wan_cache_phase_formats.py --layer "$layer" --output "/tmp/wan-$layer.json"
done
python3 scripts/check_wan_cache_phase_formats.py \
    --compare /tmp/wan-14.json /tmp/wan-17.json /tmp/wan-18.json \
    --output /tmp/wan-cache-phase.json
```
