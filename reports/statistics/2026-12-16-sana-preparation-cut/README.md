# Stable preparation cuts on matched SANA operands

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49690331388) compares three hardware-realizable activation preparation orders on the same captured SANA decoder data and compatible spatial filters. Source-side quantization reuses encoded source values in implicit im2col. Window-local quantization assigns scales to flattened im2col windows. Winograd quantization occurs after its F(2,3) input transform. Power-of-two header choices use complete groups of up to 256 values. The reported receiver is one exact single-channel contribution to four spatial outputs. The experiment covers six operators and two archived patches per operator from one decoder input, with four fixed archived filter indices per operator.

The analysis uses a deterministic ellipsoid containing the actual rounding error at the fixed headers. The four-component L2 output budget is a factor `beta` times the product of the tile and spatial filter L2 norms. Exact positive inertia gives the minimum unrestricted state for this ellipsoidal contract. The local menu uses no state, one tile sum, four 2×2 sums, eight horizontal pair sums, or all sixteen source values. The menu prices acquisition addition counts but leaves receiver correction and native storage service as separate costs.

At `beta = 1/16`, one zero-norm pair per format is kept in the archive and excluded from the following counts. The table counts only the 47 comparable nonzero fragments per format.

| Format | Preparation | Minimum unrestricted state is four | A partial local sum state suffices | ReLU margin proved and its mask reduces the minimum |
|---|---|---:|---:|---:|
| INT4 | Shared source | 47 | 0 | 17 |
| INT4 | Window local | 47 | 0 | 17 |
| INT4 | Winograd post-transform | 45 | 2 | 13 |
| E2M1 | Shared source | 47 | 0 | 9 |
| E2M1 | Window local | 47 | 0 | 9 |
| E2M1 | Winograd post-transform | 47 | 0 | 10 |

For INT4 Winograd, one of the two partial admissions needs four local sums and the other needs eight. At the looser `beta = 1/4`, partial local sums suffice for 2, 2 and 7 INT4 cases in the respective path order, and 0, 0 and 4 E2M1 cases. The unrestricted state can contain dense combinations and does not specify their runtime cost. A favorable frozen mask is counted as a valid state reduction in the last column only when the unmasked zero-state margin proof fixes the ReLU branch. In the archived result this reduction compares unrestricted ranks, not execution of a new mask-aware controller.

The independent auditor checks all 96 format cases, 288 path records, the exact correction and Gram, and the rank via characteristic-polynomial sign counts. It rejects four corruption controls. The analysis uses fixed prepared weights and exact arithmetic, not full-layer execution, a deployed scale policy, measured latency or device energy. See the [complete index](index.json) for the frozen inputs and all budgets, states and perturbation records.
