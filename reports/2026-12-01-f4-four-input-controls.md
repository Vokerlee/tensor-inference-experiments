# F4 loses fidelity in this configuration despite exact matched reconciliation

## Question

Does increasing the integer working width to 24 bits remove the output
difference from the same-source floating-transform control? Both four-input
SANA decoder runs use spatial source cells of size 4, INT8/G32 source values,
INT8/K256 operands, the same prepared weights and inverse transforms, and
24 selected convolutions with at least 128 output channels. One uses integer
scale reconciliation; the control transforms the same reconstructed source
in FP32. Inputs are reused captured decoder states.

## Findings

Both modified runs produce byte-identical aggregate NPZ containers, including
raw outputs and converted images. All 96 integer convolution calls record
zero source-value occurrences changed by scale alignment. Thus reconciliation
rounding does not explain the fidelity loss in this measured configuration.

| Input index | Image PSNR to native reference, dB, both paths |
|---|---:|
| 0 | 37.727266 |
| 1 | 32.072295 |
| 2 | 28.476029 |
| 3 | 27.600448 |
| All four combined | 30.057621 |

The corresponding F2/spatial2 configuration reaches about 39.519 dB on the
same four inputs. This changes both transform size and source-cell geometry;
it is not a one-factor demonstration that F4 itself is unsuitable. F4/spatial4
is currently a weaker fidelity candidate and cannot be selected merely from
its lower matrix-operation count or a previous single-input result.

Both paths still share source, operand and weight quantization. A matched
post-transform-only F4 control with the same weights and operand format is
needed to isolate the effect of source quantization. Equality between the
two current paths is not evidence that either reproduces native arithmetic
or meets an application-quality threshold.

## Evidence and reproduction

Both reports preserve clean source states. Integer-run HEAD is
`a2886d61d6e7163bf18d2c2ae8ec323bfdc31d2a`; floating-run HEAD is
`43e5d7bbca96969965c672ab758b129a14b9137f`. All 13 declared numerical script
hashes match the former commit for both runs; intervening commits add other
modules or evidence. The unchanged engine is
`9c2c28692c37680d9707e3f3c601418af67579ce`.

The archive `statistics/2026-12-01-f4-four-input-controls` contains two complete
reports and 22 logical attachments: four aggregate containers, 16 durable
per-input containers and two logs, with identical content deduplicated.
Independent audit verifies aggregate and 16 per-input metric records, native
reference agreement, matched contrasts and declared numerical source hashes.
Fresh restoration checks every durable container against the matching slice
of its aggregate and confirms byte-identical modified controls.

```sh
.venv/bin/python scripts/report_producer_grid_decoder.py \
    --archive reports/statistics/2026-12-01-f4-four-input-controls \
    --output results/f4-four-input-controls-independent \
    --source-commit a2886d61
```

These are consumer-local source changes, not whole-graph compressed producer
storage. The separately tested shared-block-source path changes shortcut
inputs too. Neither logical representation counts nor CUDA execution time
establish target-chip traffic, latency or energy savings.
