# Does one more observed panel repay its lifetime?

Frozen protocol before replay. Reuse the LTX post-SiLU retention arithmetic
and archive. Compare choice at arrival, one panel later and after complete
energy. Primary endpoints are encoded payload and maximum simultaneously
live bytes under a common output contract. Delaying the choice should
reduce payload occasionally but often adds too much pending BF16 storage.
Include an optimistic in-place conversion and an out-of-place control.
A winning selective policy would need to beat the immediate policy's
peak, while matching its error contract. A predeclared receiver and
same quantization menu apply to all choices.

## Results

A row has eight 256-byte BF16 panels. Seven are candidates for compression.
The last is exact and remains live. The certificate uses the already observed
original RMS energy at the selected decision time. All paths use the same
integer charge test at post-SiLU RMS 1/32 and identical affine fixtures.
After another observation the bound is recomputed for the pending panel.
Prior decisions and charges remain committed. This is a fixed greedy rule.

| Fixture | One-panel delay lowers payload | One-panel delay lowers in-place peak | One-panel delay raises in-place peak | Mean in-place peak immediate / delayed |
|---|---:|---:|---:|---:|
| Identity | 148/320 | 0/320 | 307/320 | 1033.16 / 1152.19 B |
| Negative shift | 129/320 | 1/320 | 308/320 | 1015.16 / 1142.60 B |
| Channel pattern | 210/320 | 16/320 | 119/320 | 1386.39 / 1426.08 B |

With one-panel delay, the out-of-place control improves on the immediate
out-of-place peak in 7 of 960 cases. Full deferral reaches 2048 B in the
optimistic in-place model and increases peak in every case. Full deferral
also sometimes gives a larger final payload than one-panel delay because
greedy early choices consume the shared error budget. It is not an oracle.
No points estimate the runtime distribution of native affine coefficients.

The replay uses absorbed alignment and header costs only for the existing
payload formats. It does not include bank allocation, simultaneous rows,
varying source service or consumers, arithmetic scratch or an implementation
of in-place conversion. Counting later release of the original source or
extra workspace could add costs. Lower payload alone cannot justify buffering
whole panels to wait for the remaining normalization statistic. A delayed
decision remains a viable candidate if it can reuse an existing buffer or
use compact retained information and an exact correction path.

## Reproduction

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50303184428)
checks all 960 immediate decisions and payloads against the archived run,
reconstructs the bound, and verifies all 2880 final diagnostic errors.
The first hosted run also succeeded before the archive comparison was added.
From the repository root, with the original LTX inputs and no GPU, use
`PYTHONPATH=scripts python3 reports/statistics/2026-12-18-ltx-reveal-window/replay.py --output results/ltx-reveal-window/replay.json`.
The original LTX convolution vectors are captured data. RMS normalization,
affine modulation fixtures and SiLU are modeled. No task quality or physical
runtime is measured. The evidence includes the record of every decision.
