# Finite paired Winograd and warm issue calendar

This is a finite constructed C128/N128 check of spatial
F(2×2,3×3). The
[decoder shape profile](../2026-11-30-decoder-geometry/README.md)
contains a matching SANA-Sprint layer. Its geometry is
separate from the operands in this experiment. The
[prior packed-component capsule](../2026-12-08-packed-components-receiver/README.md)
contains relevant numerical ledgers and headers for another
receiver formulation, but excludes raw weights and captures.
This pilot does not use a model checkpoint or claim
layer-output quality.

The reference is direct integer cross-correlation with
symmetric four-bit source values and weights. Reconstruct the
same result by sixteen independently transformed products
and by eleven explicit matrix-lane dots concatenating signed
pairs of transformed operands. Use an integer filter
transform scaled by two on both axes. Both inverse paths
must equal four times the direct reference before final
division. The first five issues must already recover the
first corner and must read no source plane outside its
3×3 patch. Validate the sixteen inverse basis inputs and
four complete tiles, including one extreme constant case
and three deterministic signed cases.

Test equal and differing power-of-two product scales in
a separate finite operand check. Exact aligned dots match
the sum of separately scaled dots when shifts fit.
The exponent difference of two is rejected for the
declared coefficient magnitudes and symmetric byte limit.

## Warm service result

The modeled tile accepts eleven issues and reserves
22 input and 16 output 128 B link slots per 13 ticks.
The singleton uses the following return gap to finish
its two remaining bank updates. The inverse's first
corner is ready at tick 7 in the declared model,
including a fixed three-tick issue-to-return delay.
Each accumulator bank peaks at one update in a tick.
Two completed tile buffers suffice for the declared
egress phase. Both of these input-latch policies pass:

| Input policy | Half-vector carried across tile boundary | Fixed link and matrix period |
|---|---:|---:|
| Prefill a half-vector on the final tick | 1 | 13 |
| Use one slot on each side of the singleton gap and no input on the final tick | 0 | 13 |

In the zero-carry variant there are two input slots at
ticks 0–4 and 7–11, one at ticks 5 and 6, and zero at tick 12.
It requires all sixteen available output slots at a peak
of two per tick. The output timing is local to the
inverse and is not a promised external early receiver
deadline. The input latch is assumed to receive
prepared operands on time. Neither bank update
verification nor link accounting pays for producing
those operands, cold RHS programming or dynamic
scale selection.

Reproduce with:

```sh
python3 -B scripts/check_paired_winograd_tile.py --output /tmp/paired-winograd-result.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50813150273)
at `3e0f324e75e474c1966f2dcda7b771989ff2fe9c` emitted
[result.json](result.json). Its digest was checked after
restoring the log capsule. Cycle counts are model results.
