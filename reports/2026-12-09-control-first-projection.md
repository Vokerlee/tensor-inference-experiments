# Control-preserving projection: nonlinear error and fallback gate

This experiment tests one bounded question: does a cheap norm envelope give
useful precision admissions when current selectivity controls are held fixed
and only the large content projection uses FP8? It does not evaluate a trained
network, establish novelty or estimate target energy.

## Compared executions and decision information

The constructed block uses the Mamba-2-shaped layout `[z, x, B, C, dt]`,
depthwise convolution, SiLU, a selective scan with a content skip, gate-before-
RMSNorm and a final projection. T=32, D=256, H=8, P=64 and state width N=128;
one B/C group, zero initial state/history, unit RMSNorm scale parameters and
epsilon=1e-5.
Four fixed random input seeds and two timestep-bias regimes make eight cases.
Weights are constructed BF16 values, not trained parameters.

Compare represented BF16 operands against (a) FP8 content projection with all
controls and gates unchanged and (b) FP8 for the complete input projection.
The final projection retains baseline operands in both cases. E4M3FN encoding
uses containing power-of-two scales per source row and prepared weight column.
Validation evaluates real dot products in float64; native accumulation,
rounding and convolution arithmetic are not reproduced.

The candidate uses prepared spectral norms, current source/error norms and
already required controls. No reference or receiving GEMM is available to it.
An O(T H N) per-state error ledger bounds the content-channel L2 error after
the scan. A safe SiLU Lipschitz bound, content skip, gate and normalization are
included. The prior normalization bound needs no approximate output; the
posterior variant does and may require whole-block replay. An explicitly
unavailable oracle supplies exact projection-error norms only as a diagnostic.

## Prespecified result

Budgets are 1% and 5% of each current input row's L2 norm, enforced on **every**
row in a block. This is a local absolute residual-error budget, not output-
relative error or task quality. Neither threshold was changed after execution.

| Policy or diagnostic | Blocks passing at 1% | Blocks passing at 5% |
|---|---:|---:|
| Content-only FP8, actual error | 0/8 | 0/8 |
| Complete input projection FP8, actual error | 0/8 | 0/8 |
| Prior norm-envelope admission | 0/8 | 0/8 |
| Posterior norm-envelope admission | 0/8 | 0/8 |
| Exact-projection-error oracle plus remaining envelope | 0/8 | 0/8 |

Both low-format executions violate the actual budgets in every case. There is
therefore no feasible low-format block here on which to measure missed
admissions; zero admissions alone does not demonstrate a controller failure.

Across cases, maximum row error is 5.0983–6.5478% of input norm for content-only
FP8 and 7.3840–34.4985% for complete input-projection FP8. This constructed
comparison supports protecting controls; it does not demonstrate a trained-
model benefit or a successful adaptive policy. Posterior bounds reach over a
million times the 1% budget. Even exact projection-error norms do not rescue
the downstream envelope. Its accumulation/normalization conservatism and the
absence of a budget-feasible low execution are separate obstacles. These
cases do not establish which obstacle dominates on trained parameters.

Separate counterexamples show why forgetting alone is insufficient: exact
zero-order-hold bounded-input gain can remain constant as decay increases,
while variance gain increases. A tenfold common gate attenuation before
RMSNorm changes a small angular error by only about 0.1%. Altered transition
coefficients create an error despite unchanged content. These are standard
identities and constructed checks, not new mathematical contributions.

## Paid fallback boundary

Count fixed K128/N128 BF16 and K256/N128 FP8 input issues per streamed M row.
Role tails occupy separate prepared panels; output projection remains BF16.
These are illustrative whole-projection issue counts, not cycles or energy.

| Model width D | Baseline total | Content-only FP8 total | Content replay | All input projection FP8 total |
|---:|---:|---:|---:|---:|
| 256 | 30 | 26 | 8 | 19 |
| 1024 | 408 | 344 | 128 | 268 |
| 2048 | 1584 | 1328 | 512 | 1048 |

In each geometry, posterior speculation needs acceptance above 50% merely to
beat baseline issue counts. With zero admissions, the D=1024 count becomes
472 rather than 408. This excludes observer/codec service, scan/normalization
replay, source/state/history retention, scale metadata, weight programming and
prepared-format storage. Inputs remain 256 bytes/cycle and returns 128 FP32
values; no inference about their energy follows from these counts.

## Decision and reproducibility

Park this norm-envelope precision rule. The observed gate does not justify a
trained-network campaign, wider threshold sweep or claimed energy saving.
Other control representations and policies remain separate questions.

The central literature now records Mamba-2/SSD dependencies, Quamba's scoped
recurrence theorem, Quamba2's prepared grouping/search, and GateRQ's actual
gate-first lookup refinement. Generic control-first precision is established
prior territory; operand scheduling differences alone do not prove novelty.

[Complete evidence and independent replay](statistics/2026-12-09-control-first-projection/README.md)
preserve both numerically identical producer interfaces, all 110 arrays, public
source identities and resource logs. Replay checks 24 dense temporal operators,
768 row outputs, 2048 head-error records, 16 decisions and three geometries per
version. No model, checkpoint, package or capture download was needed.
