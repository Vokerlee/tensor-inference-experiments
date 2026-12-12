# Limited activation copies across output panels

Two nominal A4 copies improve the recorded product SSE over a one-copy
oracle, most strongly in the first DINOv3 QKV. They do not approach ordinary
A8 fidelity in this candidate bank: total A4 SSE remains about30–297 times
A8 SSE across the12 operators, and no recorded A4 source row reaches its
A8 SSE. This parks this bank as a two-copy replacement for A8 at matched
receiving SSE. It does not exclude other code generators or task tolerances.

## Changed action and exact comparison

The earlier rounding experiment required one source copy for every output
panel. This diagnostic permits at most1,2 or4 nominal copies per source row
and routes one copy to each disjoint128-column output panel. Each panel still
uses one product. Copies are alternatives, rather than additive correction
branches or extra receiving products.

The bank is nearest rounding and the existing proxy-selected rank1/2/4 rules,
all with the same group32 power-of-two grid at each bit width. Rank32 is a
separate expensive diagnostic. No rounding method was newly fitted or
generated for a particular receiver panel.

For every row, subset enumeration minimizes the sum of panel SSE within the
capacity limit. A one-copy oracle is the stronger comparator, rather than
nearest alone. A four-copy oracle and cohort-fixed routes are also retained.
Ties prefer fewer slots and then lexicographic method indices. The oracle
knows reference errors and receives free method selection and generation.
It is an optimistic finite-bank screen, not an online hardware controller.

The producer sums stored binary64 scores on an exact integer lattice. The
independent auditor reads ZIP/NPY words without NumPy or producer imports,
decodes their IEEE representation and uses dynamic programming over panel
routes and candidate masks. Both preserve cross-input-group effects already
present in each saved full-K panel score. They do not revalidate the original
FP64 matrix products or a finite target-device accumulation graph.

## All operator results at A4

Ratios below compare total SSE over all recorded rows. A value below one in
the first ratio is an incremental gain from allowing two copies. These are
squared errors, not RMS error ratios or task-accuracy measurements.

| Model / layer | Actual M × N × K | Two-copy / one-copy oracle | Two-copy / A8 nearest |
|---|---:|---:|---:|
| ConvNeXt V2 `stages.0.blocks.0.mlp.fc2` |256 × 96 × 384|1.000000|192.7540|
| ConvNeXt V2 `stages.1.blocks.0.mlp.fc1` |256 × 768 × 192|0.971137|283.3212|
| ConvNeXt V2 `stages.1.blocks.0.mlp.fc2` |256 × 192 × 768|0.976733|250.0101|
| ConvNeXt V2 `stages.2.blocks.0.mlp.fc1` |196 × 1536 × 384|0.968997|286.8695|
| ConvNeXt V2 `stages.2.blocks.0.mlp.fc2` |196 × 384 × 1536|0.972515|251.4968|
| ConvNeXt V2 `stages.3.blocks.0.mlp.fc1` |49 × 3072 × 768|0.965950|297.2343|
| ConvNeXt V2 `stages.3.blocks.0.mlp.fc2` |49 × 768 × 3072|0.977235|83.6944|
| ConvNeXt V2 `head.fc` |1 × 1000 × 768|0.946000|261.2813|
| DINOv3 `blocks.0.attn.qkv` |256 × 1152 × 384|0.765517|29.8959|
| DINOv3 `blocks.0.attn.proj` |256 × 384 × 384|0.989769|29.8886|
| DINOv3 `blocks.0.mlp.fc1` |256 × 1536 × 384|0.967666|258.9503|
| DINOv3 `blocks.0.mlp.fc2` |256 × 384 × 1536|0.987608|118.0206|

All4566 row/bit cases at A4 and A8, capacity1/2/4 assignments, per-panel
routes, cohort-fixed controls, rank32 scores and exact totals remain in the
complete report. No favorable row or operator was selected for the table.
The single-panel operator cannot benefit from extra copies under this
objective. The one-row classification head is not a large input sample.

## Costs and limits

With K source values, P output panels, b code bits and C actual slots, the
logical per-row ledger records C×ceil(Kb/8) code bytes, shared scale headers
4×ceil(K/32), and ceil(P×ceil(log2 C)/8) routing bytes. These headers describe
the archive's group32 exponent container. Two A4 copies equal one A8 copy
in code bytes, with additional route bytes. Metadata, coefficient residency,
candidate generation, source retention, alignment, ports and switching are
not included in that partial ledger and are not assumed free.

The old archive does not retain the actual candidate codes. Slots therefore
refer to nominal method choices; code identity or a codec implementation is
not inferred from equal scores. Newly synthesized panel-specific rounding
vectors are outside the bank. This screen is not an upper bound on their
possible gain or on every receiver-aware quantizer.

The original campaign reconstructed BF16 operands and audited FP64 products
of source error and weights. Routing these scores is not a native INT4
execution, a demonstrated K512 mode, an array cycle measurement or an energy
result. M is streamed as recorded, including49 and1; it is not padded to128.
No complete neural network or final task was rerun. The earlier local-to-task
failure remains an important [separate result](2026-11-24-activation-rounding.md).

## Evidence and reproduction

[Preserved evidence](statistics/2026-12-12-rounding-copy-oracle/README.md)
contains the full report, independent audit, both failed-job controls and a
losslessly reconstructable successful hosted log. Hosted run
[48970598798](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48970598798)
passed six hand-anchor tests and independent replay of all4566 cases at source
`bcec988c3397d9f6e6dabd6822442b9e50810c85`. The source tag is
`research/rounding-copies-source-20261212`.

The parent is only the corrected adjacent-level campaign from24November,
all12 ConvNeXt V2 Tiny/DINOv3 Small operators. Its JSON and every selected
NPZ are hash checked. Input NPZ bytes:11966955. No preliminary campaign,
new model, weights, receiving product, calibration or random draw was used.

```sh
python3 scripts/probe_rounding_copy_oracle.py --output results/copy-oracle-replay
python3 scripts/audit_rounding_copy_oracle.py results/copy-oracle-replay
```

Use the exact owning package pins and bounded CPU configuration in the
recorded workflow. The first attempt failed test-module imports before any
data processing. The second passed all numerical steps and failed the raw
report export cap; the final change enables lossless compression after audit.
These are preserved execution controls, not additional independent samples.
