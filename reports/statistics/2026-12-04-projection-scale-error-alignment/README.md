# Local projection error alignment — 4 December 2026

This capsule preserves per-row diagnostics from one native LTX-Video0.9.7-dev
trajectory (161 frames,512×704,50 denoising steps). It covers the first and last
transformer blocks' self-attention and FFN output projections at steps0,24,49,
with four sampled rows per invocation:12 calls and48 rows. The checkpoint revision
is `2101082f5eb5540770a2df43747feadb6f69b889`. These selected rows are not a
representative activation dataset or a complete modified-generator evaluation.

## Observation

Fixed W8/POT receiving weights are identical across the three source formats.
For an original reference output `native`, fixed-weight reference `fixed`,
candidate output `candidate` and current branch gate `g`, the vectors are
`w = g*(fixed-native)` and `a = g*(candidate-fixed)`. Each saved row checks
`||w+a||² = ||w||² + ||a||² + 2<w,a>`. Gate application here is FP64 before
residual addition; the native BF16 gate/add arithmetic is not reproduced.

| Receiving contract | Source grid | Lower activation error than POT | Lower total error than POT | Lower activation but higher total error |
|---|---|---:|---:|---:|
| Ideal grid, before bias | dyadic3 | 46/48 | 39/48 | 7/48 |
| Ideal grid, before bias | linear | 48/48 | 42/48 | 6/48 |
| BF16 operand, before bias | dyadic3 | 45/48 | 40/48 | 5/48 |
| BF16 operand, before bias | linear | 48/48 | 44/48 | 4/48 |
| Declared integer partials, bias and BF16 store | dyadic3 | 45/48 | 44/48 | 1/48 |
| Declared integer partials, bias and BF16 store | linear | 44/48 | 43/48 | 2/48 |

Thus an activation-only ranking and a total-error ranking can differ on actual
sampled receiver outputs. Bias/store arithmetic can also change the ranking.
This supports separate native, fixed-weight and arithmetic-matched controls.
It does not establish a new quantizer, universal scale-format ordering, final
network quality, accumulation across layers or hardware energy reduction.
The error decomposition is an elementary identity, not a novelty claim.

## Evidence and reproduction boundary

`index.json` verifies the compressed complete report, including all48 row
records,432 error decompositions, source revisions, parent report identities,
three arithmetic contracts and nine aggregate summaries. The exact executed
analysis is `scripts/analyze_projection_scale_errors.py` at the source commit
recorded in the report. It reads preserved receiver outputs and performs no
additional matrix products.

The parent full-resolution native capture, local scale-format experiment and
independent audit currently remain local. Their arrays are **not included in
this small diagnostic capsule**; its integrity verification does not recreate
or independently certify those parent experiments. In particular, the existing
published nine-frame256px native capture is a different input and cannot replace
these parents. With the matching completed parent directories, run:

```sh
OPENBLAS_NUM_THREADS=1 python scripts/analyze_projection_scale_errors.py \
    --evidence "$TASK_SCALE_EVIDENCE" \
    --audit "$TASK_SCALE_AUDIT" \
    --capture "$TASK_NATIVE_CAPTURE" \
    --output results/projection-scale-error-alignment
```

This executes offline diagnostics only. Fixed-weight and activation error vectors
are unavailable to the proposed deployed decision without additional work; they
are not advertised as cheap hardware observations. No GPU timing is converted
into target cycles or energy.
