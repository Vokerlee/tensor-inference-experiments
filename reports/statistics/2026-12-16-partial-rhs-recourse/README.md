# Partial weight residency before learned GEMM dispatch

The [paired-operand solver](../2026-12-16-causal-operand-recourse/README.md)
used one transfer per operand. This experiment extends the
per-group certificate to a one-token left vector paired with a
multi-token right panel. It also examines incoming weight
traffic in the [learned GEMM scan-order schedules](../2026-12-16-learned-gemm-scan-order/README.md).

## Exact residual after a given prefetch plan

Each possible final request needs a left vector of one token and
a right panel of \(W_v\) tokens. A request \((u,v)\) has
\(b_{uv}\) final transfer slots usable by either operand.
If \(z_u,z_v\) are the resident token counts just before the
final reveal, feasibility is equivalent to
\(z_u+z_v\ge h_{uv}=\max(0,1+W_v-b_{uv})\). The right
payload can be retained in parts. Storage is sufficient for
the chosen tokens and all missing tokens can use the declared
final slots.

For each right panel, let \(H_v=\max_u h_{uv}\) and write
\(F_v=\max(0,H_v-1)\). Because a left vector can supply at most
one token, every solution must bring the panel up to \(F_v\)
before the final reveal. After paying this floor, lower
requirements are covered. An uncovered maximum requirement
needs either the left vector or one more token of the right
panel. If the panel is already full, the left vector is forced.
The remaining choices are a unit bipartite vertex cover.
The compulsory panel transfers, forced left transfers, and
matching size give an exact minimum number of middle transfers
for the given early state. The general choice of a common
early state across groups is still separate.

Independent exhaustive transfer enumeration agrees in all
2,304 controls, including 936 where the compulsory panel
floor requires a new transfer. The audit checks both the
attaining transfer vector and its matching lower witness.

## What remains after the observed format decision

The capture is ConvNeXt V2 stages.1.blocks.0.mlp.fc2. Each
sampled slice of its stored FP32 weights has \(256\times128\)
elements, occupying 128 KiB or 512 tokens at 256 bytes per
transfer. The three K slices are reused across distinct
activation rows. Among selected issue sites, the three weight
slices serve two, six and four distinct captured rows,
respectively. Thus a right address can have several left
neighbors even within this small captured panel.

The audit analyzes 108 archived event graphs with 216
repeating schedules, keeping the certified masks and all
scheduled transfers fixed. For each selected narrow issue,
it counts genuinely idle link slots starting after the
observer completes and ending before the scheduled LHS send.
This assumes an added RHS load uses the same link, retains
its data and leaves the original timetable intact. The
periodic scan includes a guard from the preceding cycle
when the issue window wraps the boundary.

Across 2,228 issue windows, the largest span was 53 model
ticks and the largest number of usable slots was **nine**.
In the recorded example with nine usable slots, the span
was 46 ticks and the remaining link slots already carried
scheduled traffic.

| Weight payload | Full load | Must already be present at decision, even in the best observed window |
| --- | ---: | ---: |
| Stored FP32 slice | 512 tokens | At least 503 tokens (128,768 bytes) |
| Hypothetical INT8 slice of the same dimensions | 128 tokens | At least 119 tokens (30,464 bytes) |

The INT8 row is a byte-count sensitivity calculation. The
experiment does not quantize the learned weights. The lower
bounds preserve the archived LHS send times. An architecture
may change them by adding a weight port, reserving bandwidth
earlier, or producing a different legal timetable. The
sampled observer delays all leave too few slots for a full
cold weight load in the archived issue windows.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49825178408)
checks the exact weighted address cases, revalidates the
periodic witnesses and independently counts link slots. The
[archive index](index.json) binds the existing snapshots and
this replay. Counts of repeated issue windows cover model
settings, with no claim about their frequency in deployed
inference. Physical energy, latency and task accuracy are
outside the experiment.
