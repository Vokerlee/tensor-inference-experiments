# Current scale sharing in complete cropped decoder forwards

Current inverse-axis scale sharing now runs inside a complete SANA decoder
forward, rather than only on frozen convolution inputs. The modest R2/R4
tradeoff survives this first small quality check. Neither the adaptive rule
nor the combined-scale arithmetic is established as a final algorithm.

The experiment reuses one existing central 4x4 latent crop and produces a
128x128 output. Twelve ordinary convolutions are modified, covering 50.4724%
of dense 3x3-convolution MACs in this cropped decode. This is not the fraction
of total model compute or energy, nor a full 1024px generation benchmark.
Two fresh native forwards match the historical native reference exactly in
each campaign. No new model, capture, image or output-tensor file is stored.

## Execution and matched controls

Weights are transformed and quantized once per selected convolution. Activation
grids and sharing decisions are recomputed from its currently propagated inputs,
once per K<=256 group and reused across N<=128 output panels. Batched CPU
`torch._int_mm` executes the INT8 products. Host timing is not target latency.
The batched inverse matches the older per-window numerical oracle for both
axes, channel/output tails and multiple K groups. Exception tests include the
failed combined-scale formation in fallback counts.

The coordinate control uses independent activation/weight coordinate scales.
Weight-axis OFF changes only the prepared weight grouping. Other controls use
that same coarse weight bank. R2/R4 admit activation sharing from current
range ratios and structural support. Combined scaling forms alpha*beta once
and reuses it for two inverse outputs, changing FP32 association. Every control
has 393,216 modeled K256/N128 issue vectors and fixed 512B FP32 returns per
issued vector; each executes 6,144 software INT8 calls. These counts do not
establish a physical pipeline, memory schedule, clock or energy improvement.

| Policy | Raw relative L2, row | Pixel PSNR, row (dB) | Raw relative L2, column | Pixel PSNR, column (dB) |
|---|---:|---:|---:|---:|
| Coordinate |0.00340507|56.6124|0.00343658|56.5167|
| Weight-axis OFF |0.00356054|56.1990|0.00357248|56.2791|
| Always ON, combined |0.00477148|53.9789|0.00462921|54.2411|
| R2, sequential |0.00354383|56.1817|0.00360402|56.1588|
| R2, combined |0.00353738|56.2470|0.00359498|56.1773|
| R4, combined |0.00367166|55.8918|0.00367940|55.9652|

Row/column inverse graphs have different FP32 association, including in their
coordinate controls. Their output differences cannot all be attributed to
quantization grouping. Pixel PSNR is fidelity to the native crop, not semantic
quality, FID or population accuracy. The archived reports retain tails, clipping
counts, layer identities, native repeats and all current source headers.

## Fixed groups are necessary controls

Four fixed controls share exactly one predeclared transform group and leave
the other three independent. Each shares 25% of current decision groups, has
the same scale-operation count and needs no additional range-ratio selection.
All four results are retained; choosing their best result afterwards is an
offline comparison, not a deployed input-aware algorithm.

| Fixed group | Row PSNR (dB) | Column PSNR (dB) |
|---|---:|---:|
| 0 |56.1833|56.2818|
| 1 |54.1582|54.6725|
| 2 |56.1104|56.2299|
| 3 |56.0752|56.3823|

OFF has 100,663,296 scalar scale multiplications. All fixed controls have
84,934,656, versus R2 combined 85,802,496 for row and 64,930,816 for column.
Thus row R2 gives slightly better fidelity than these fixed controls at slightly
more scale work; the best observed column fixed control is more accurate but
costs more work than column R2. Neither observation establishes universal
dominance. Additional selection/retention costs still matter. The common eager
inverse performs 78,643,200 scalar additions. Prior known-zero pruning is a
separate common baseline benefit, not new adaptive credit.

Prepared-bank payload sums to 31,948,800B across the twelve layers. It is not
their simultaneous live SRAM requirement. The numerical batch implementation
does not prove a bounded physical allocator or port-feasible schedule.

## Local arithmetic error does not predict full-forward discrepancy

Previous frozen-operator combined-scale changes had additional relative norms
around 1e-8. In the complete cropped forward, row combined versus sequential
R2 differs by relative L2 0.00124778. This is a different scope with repeated
injections, changed inputs and BF16 retirement, not a measured condition number
or a causal amplification ratio obtained by dividing the two numbers.

Exact header comparison finds 43 row routing flips: 21 OFF->ON and 22 ON->OFF.
The net shared count changes by only -1 and must not be reported as one flip.
Column mode has 48 flips: 18 OFF->ON and 30 ON->OFF. An independent audit checks
the current range equations, selected-step hashes, coverage and action counts;
its tests include opposing switches that cancel in the net count.

A separate offline diagnostic freezes only the Boolean row R2 routing to the
sequential run while recomputing all current activation values, scales and codes.
All saved decisions are consumed exactly. The resulting combined forward still
differs from sequential by relative L2 0.00125218. Fixing routing does not remove
the discrepancy; live scale/code/BF16 propagation remains. This diagnostic is
not a proposed calibrated runtime policy, and subtracting these norms would
not identify a percentage caused by routing changes.

## Reproduction and evidence

Existing local reference and scope reports are prerequisites. Each run loads
only the cached decoder, excluding encoder weights. For example:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python \
  scripts/probe_cpu_sana_axis_sharing.py \
  --reference results/cpu-sana-reference128-20261206/report.json \
  --scope results/cpu-sana-ordinary12-128-20261207/report.json \
  --axis row --output results/axis-decoder-row-reproduction
```

Use the four `fixed0-combined` through `fixed3-combined` cases for static controls.
The routing diagnostic uses `range2-sequential range2-combined
range2-combined-fixed` and `--decision-reference` pointing to the original row
report. `audit_cpu_axis_headers.py` independently audits all five campaigns.
Output directories must be new; statistics are saved, output arrays are not.

[Thirteen immutable statistical payloads](statistics/2026-12-08-axis-decoder/README.md)
include five full-forward reports, their compressed current headers, two audits
and resource evidence. Executed historical source commits and script hashes are
preserved. The final regression run passes 604 tests, including the subsequent
source-grid tests. All recorded jobs finish with zero OOM events under 3GiB,
no swap and a live host-disk guard. The largest recorded cgroup peak is about
2.50GiB. These host measurements do not measure accelerator memory or energy.

The next algorithmic screen separates one coordinate's range from the other
three; [its source-only results](2026-12-08-three-plus-one-sources.md) are not
yet an executed changed inverse or whole-network validation.
