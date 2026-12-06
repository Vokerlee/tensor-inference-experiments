# Width-budget regressions mainly increase activation error

The two layers worsened by width-ratio16 were replayed on both existing SANA
development inputs. In all four cases, the increased activation-error energy
explains approximately 97.6–101.7% of the increased output squared error. The
persistent/activation cross term contributes little, and partly offsets the
increase in the two `up_blocks.4.0.conv` cases. Loss of compensation with the
fixed preparation error is therefore not the principal explanation here.

## Declared finite references

The starting point is the unchanged [prefix experiment](2026-12-06-prefix-refinement.md).
Let X be its saved FP32 transformed source, promoted to binary64, and Wq the
fixed I8 weights reconstructed with their FP32 steps in binary64. Y* is the
stored spatial-convolution binary64 reference. Y0 is the binary64 XWq product,
ordered K-group sum, inverse and bias. The persistent component E0 = Y0 − Y*
includes both fixed weight preparation and FP32 input/weight transform effects;
it must not be interpreted as isolated weight error.

For each unchanged policy, Xa denotes reconstructed selected activation codes.
Its activation contribution Ea is the binary64 product (Xa − X)Wq followed by
the linear inverse, without bias. The remaining arithmetic component is
Er = Yactual − (Y0 + Ea), where Yactual follows the published integer product
and FP32 scale/K/inverse/bias graph. These are finite reference definitions,
not exact real arithmetic. The exact additive decomposition implies that
squared error includes component norms and signed cross terms.

Additional products are offline diagnostic oracles. They are not available
to the deployed controller and are not omitted from a proposed runtime cost.
No policy or coefficient was tuned using these diagnostics.

## All four preselected regressions

Changes below are width-ratio16 minus fixed S8. Values are squared output-error
units, not target energy. The final column is the ratio of output L2 errors.

| Input | Layer | Change in activation squared norm | Change in persistent/activation cross | Change in observed squared error | L2 ratio |
|---|---|---:|---:|---:|---:|
| 0 | conv_in | 20.415966 | 0.507636 | 20.923598 | 1.119306 |
| 0 | up_blocks.4.0.conv | 21.538439 | −0.208197 | 21.330241 | 1.105049 |
| 1 | conv_in | 28.697599 | 0.095676 | 28.793277 | 1.144632 |
| 1 | up_blocks.4.0.conv | 27.076184 | −0.452027 | 26.624156 | 1.118403 |

The finite-arithmetic contribution to these changes has absolute magnitude
at most 3.81e−6. Source reconstruction squared error also increases in every
case. `conv_in` changes from 691/684 refined rows to none; the other layer
changes from 2083/2069 to 1020/984. The width-based cost surrogate therefore
actually removes useful precision here. This does not establish a general
monotonic relationship between source error and final network quality.

## Independent checks and consequences

The independent auditor does not import the new component helper, diagnostic
executor or causal encoder. Historical grids, source loader, W8 preparation
and inverse remain shared and hash-bound. Complete grid selection, binary64
integer products and fixed FP32 retirement reproduce all published outputs.
Separate per-region dot reductions verify component norms and cross terms;
a direct XaWq product checks the additive binary64 reference with maximum
absolute difference 2.14e−14. Checks cover 4325376 source values, 20971520
integer outputs, 2097152 final values and 128 policy/region combinations.
All 37 component/prefix tests pass.

The [capsule](statistics/2026-12-06-refinement-error-components/README.md)
preserves both full reports, four compact per-region attachments and logs.
These four cases were selected after observing local regressions, not drawn
as an untouched test set. No full model was run in this diagnostic. The
aggregate cost/error candidate remains eligible for a task-level test, but
these regressions cannot be dismissed as merely a cancellation artifact.
