# Pre-product stochastic projection bounds

`scripts/stochastic_projection_risk.py` is a NumPy research reference for a
linear residual contribution `(a W) diag(g)`. `W[K,N]` is fixed, `a` is a current
source row, and `g[N]` is a current known output gate. An existing residual `x[N]`
is already available before that projection. The implementation uses its panel
norms for a local budget; it never receives the unknown full-precision product.

This evaluates established quadratic-tail inequalities, not a whole-network
accuracy certificate. See [Hsu et al.](https://doi.org/10.1214/ECP.v17-2079) and
[Croci et al.](https://doi.org/10.1098/rsos.211631) for probability assumptions
and stochastic-rounding arithmetic. This module's matrix-norm algebra is standard.

## Information and timing

- `prepare_geometry` prepares Frobenius norms over K groups/N panels and a
  spectral-norm upper estimate per output panel. Its Gram products are **offline
  fixed-weight preparation**. Weights may already represent a fixed W8/POT
  baseline; activation calibration is not part of this preparation.
- `current_gate` collapses gate maxima into the prepared coefficients once per
  invocation. It divides the requested row failure probability among N panels.
- `rounding_proxy` consumes current source steps and actual nonzero-group flags.
  The steps must cover the values without clipping. A group conventionally
  stored with scale1 but containing only zeros has exactly zero noise proxy.
- `estimate` uses scalar/vector arithmetic per source row and output panel.
- `accept` compares the resulting squared bound with `tolerance² ||x_panel||²`.
  It uses current carried-residual norms, never an output/reference GEMM.

For centered independent rounding with source interval width `s`, Hoeffding's
proxy is `s²/4`. Fixed weights and current gates give a trace upper bound `V`
and a spectral upper bound `L`. The reference evaluates `Q = 2V + 3Lt`, with
`t = log(panel_count / alpha_row)`. This conservatively replaces the standard
square-root term using Young's inequality. Nearest rounding of an r-bit
probability threshold introduces a mean-bias allowance bounded by
`K L / 2^(2r)`; a fixed Young parameter1/16 combines it with Q.

Output panels occupy disjoint coordinates. Keeping each panel's contribution
within its residual-relative budget also bounds their concatenated contribution.
The union bound on failure needs no independence between output panels. Ideal
independent stochastic draws **across source coordinates** remain an assumption.

## Limits and hardware interpretation

The bound concerns the ideal linear contribution before an output store.
Weight error relative to native weights, integer/scaled partial accumulation,
BF16 stores, the residual addition, subsequent nonlinear propagation and task
quality remain separate. FP64 preparatory allowances are included; the complete
metadata/decision path is not a rigorously outward-rounded target implementation.
Tested values must also avoid FP64 underflow/overflow. A PRNG does not establish
ideal independence simply by being seeded.

The random-error identity belongs to the logical quantization event. If an
activation is encoded once and its code is reused across N panels, branches
or overlapping convolution windows, those reads share its rounding error.
They are not fresh independent draws. The panel union bound above remains
valid without panel independence; summing energy variances as if all reused
outputs were independent would require a different justification. Source
aliases must be retained even when physical windows or memory banks differ.
Equal values at separately encoded positions do not alone imply shared draws.
This matrix-row reference does not validate a pre-im2col reuse policy.
Encoding choices and the fixed gate must satisfy the stated conditional law;
coin-dependent feedback or selection needs its own joint-law analysis.

`alpha_row` covers one row. Reusing that value for every row/layer/step does not
make it a whole-network failure probability or quality bound. Local budgets also
do not replace a bound on subsequent error amplification. Evaluate modified
complete networks before making task-level conclusions.

Default groups256 and panels128 describe a **proposed** INT8 receiving mode.
They do not infer INT8 support from the accelerator's stated FP8 dimensions.
Per-panel mixed modes require source lifetime, compaction, scale metadata and
weight-format handling. If one panel needs BF16, the full-precision source may
still need retention. Accepted panels are not automatically reduced SRAM reads,
energy, or target cycles. Additional reference products in a diagnostic probe
must never be included in the deployed decision.

## Reproduce the SANA operand probe

The model-specific capture uses the pinned local SANA-Sprint snapshot, its real
28-block, official two-step1024 trajectory, one prompt/seed and16 sampled rows
per invocation. Source code must be committed before producing reports. These
commands never download weights:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/sana_projection_capture.py \
    --output results/sana-projection-capture
python scripts/projection_probe_data.py \
    --capture results/sana-projection-capture \
    --checkpoint "$TASK_SANA_CHECKPOINT" \
    --output results/sana-projection-weights
python scripts/probe_stochastic_projection.py \
    --capture results/sana-projection-capture \
    --weights results/sana-projection-weights \
    --output results/sana-stochastic-projection-probe
python scripts/audit_stochastic_projection.py \
    --capture results/sana-projection-capture \
    --weights results/sana-projection-weights \
    --probe results/sana-stochastic-projection-probe \
    --output results/sana-stochastic-projection-audit
```

`TASK_SANA_CHECKPOINT` is the already-cached snapshot directory. Weight restoration
checks checkpoint/array identities and exact owned-NPZ hashes. A portable capsule
can omit model weights and restore them from that pinned local checkpoint.

The independent auditor uses NumPy/stdlib and does not import the quantizer,
controller or Torch. It replays every saved stochastic code realization, fixed
weight preparation, reference projection, local error, probability-bound term
and selection mask. The source hashes and immutable Git commits are checked.
Native network mathematics and the statistical independence of RNG streams
remain inherited. Captured/unhooked native latent bytes are compared explicitly.

Eight random realizations on a small discovery sample do not validate a rare
failure probability. The probe does not run a quantized complete generator.
