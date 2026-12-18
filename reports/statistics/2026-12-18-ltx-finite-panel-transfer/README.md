# Transfer of gate-prioritized panel issue to LTX

Protocol set before replay. Take all three archived steps, self-attention
and FFN output projections, and blocks divisible by four. This selects
72 captured calls and 288 producer rows. Compare a common order per call
computed only from the first observed gate, an independent row-gate
order diagnostic, the archived order, and reverse order as a placebo.
Use the same N128 formats and two BF16 roundings as the SANA experiment.
The captured transformer adds the gate product to the skip at these
specific cuts. Native kernel fusion and the downstream network remain
outside the declared receiver. The first gate is an early value from
the timestep computation. Per-row reordering is not assumed to be possible
in a batch. Measure whether the common order still gives a gain and what
happens when skip ordering is or is not coordinated.

Prediction. A gate-based order may transfer if gate energy is sufficiently
skewed and predicts downstream reference energy. A weaker result than
SANA, including loss against reverse order, would identify a scope limit.
Do not tune the order based on the observed output. Use exact greedy
and the already verified finite residual allowance. Compare byte cost
and bounded service sensitivity separately.

Follow-up predeclared after reverse order nearly matched the planned gate
order. Move only the last panel or only the highest gate panel to the
front, preserving the rest. Measure how much finite reference energy
these panels release. Also price the simple orders on the same modeled
service profiles. This checks whether a one-panel priority, which
requires less address sequencing than full sorting, suffices on this
capture.

## Results

The arithmetic uses the captured BF16 output, gate and skip from matched
hooks. The finite reference is BF16 RNE at the multiplication and addition.
The raw route uses 1,179,648 B for each operation family at all tolerances.
All tested choices obey their prefix error contract. The residual certificate
was inherited from the earlier SANA run without changing its formula.

| Operation and tolerance | Native panel order | Common gate order | Reverse | Last panel first |
|---|---:|---:|---:|---:|
| FFN, 1/256 | 826,706 B | 684,898 B | 689,414 B | 689,186 B |
| Self-attention, 1/256 | 830,626 B | 673,108 B | 676,974 B | 674,520 B |

At 1/128 reverse order is slightly better than the full gate order for both
operations under this certificate. At 1/256 gate ordering saves
299,326 B total, of which moving only the last panel first saves 293,626 B,
about 98.1%. The largest gate panel is last in all 288 rows and the
per-row gate order equals the first-row order in every captured call.
The last panel contains approximately 60.0% and 70.1% of reference
energy on average for FFN and self-attention respectively. The native
first panel contains around 1.0% and 0.9%. This is evidence for realizing
early credit, and a negative result for the need to sort dynamically in
this sample. The sample comes from one trajectory and does not establish
stable tail-channel dominance on other generations or checkpoints.

At 128 lanes and 16 B/tick, with four extra vector passes and coordinated
skip, the FFN model completes in 56,860 ticks for native packing,
48,857 for full gate order and 49,069 for last-panel-first. The corresponding
self-attention totals are 57,079, 48,235 and 48,297. Each family has 74,016
ticks for the same fixed wide control. Without skip coordination the full
gate order rises to 66,713 for FFN and 66,091 for self-attention. These
are sums over 144 rows per family in an abstract gate-and-add service
model. They omit changes to matrix service, weight refills, physical
bank costs and end-to-end inference quality.

## Verification

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50308375555)
checks both archived gate-and-add sites against the captured transformer,
verifies hashes of the selected calls and checks all choices against
the finite reference. The earlier full-order replay succeeded independently
before the one-panel controls were added. Use PYTHONPATH=scripts
with this directory's replay.py and --output ending in .json.gz.
The result capsule and its complete log are retained here.
