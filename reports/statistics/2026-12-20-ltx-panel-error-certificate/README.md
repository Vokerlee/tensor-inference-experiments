# Panel error certificates through the LTX SiLU and Conv3D receiver

The [native connected replay](../2026-12-20-ltx-silu-conv-precision-transfer/README.md)
showed that accepting a format at SiLU alone can fail at its next
convolution. The [held attention heads](../2026-12-20-attention-finalizer-transfer/README.md)
showed that a conservative numerical certificate can reject choices
which exact receiver arithmetic accepts. This replay asks whether
weights known before input arrival suffice to recover any such
choices for a different connected graph.

## Method

Reuse both native decoder cuts and both spatial resolutions. The
input of the first cut comes from a convolution. In the second,
it comes from a BF16 residual sum. Keep the saved inverse RMS, the
same BF16 affine and SiLU, the same following N128 convolution
windows, the SiLU RMS allowance of 1/32 and the Conv3D relative
row-RMS allowance of 1/256. Enumerate the same 16,384 fixed masks,
including exact representations. Compare masks at 1,536 and
1,664 bytes using the same modeled storage and worst row ticks.
The extended budget exposes cases where the exact static
selection is feasible at the held resolution.

For each panel, let $d_i$ be the 27-position window of differences
at the SiLU output, $x_i = \lVert d_i \rVert_2$, and $W_i$ be the
corresponding matrix of convolution weights. The exact pre-round
response is $\sum_i d_i W_i$. To bound its length from the window
norms, set $G_i = W_i^T W_i$ and take $a_i^2$ from the absolute
row-sum bound on $G_i$. For distinct panels, use the smaller of
$a_i a_j$ and $\sqrt{\operatorname{tr}(G_i G_j)}$ as $b_{ij}$.
The second term bounds the operator norm of $W_iW_j^T$ by
its Frobenius norm. Set $b_{ii} = a_i^2$. The full bound is
$\sqrt{\sum_{ij} b_{ij} x_i x_j}$.

Compare this bound with the independent sum $\sum_i a_i x_i$
and with the sum of grouped bounds. Freeze the grouping from
weights alone by repeatedly pairing remaining panels with the
lowest ratio $b_{ij}/(a_i a_j)$, breaking ties by panel index.
Pairing does not use either resolution's activation data.
Round outward for the FP64 arithmetic used in the replay.
At the BF16 boundary, intersect a componentwise rounding
interval with a bound on the rounded response norm. Both
use archived wide output. This favors the certificate because
the wide output is unavailable ahead of the actual receiver.
The archived residual norms also require both SiLU alternatives.
Neither source is priced as a runtime observation.

For diagnosis only, compare the pre-round exact sum, the sum of
individually evaluated panel response norms and the sum of paired
response norms. The signed cross term is the excess of squared
joint response over the sum of squared panel responses. Negative
values identify mutual cancellation before BF16 rounding.
Compare pre-round and BF16 admissibility separately. The signed
diagnostics evaluate the receiver responses and do not propose
doing so before choosing a format on the accelerator.

## Results

| Cut | Resolution | Local candidates / exact BF16 passes, 1,536 B | Local candidates / exact BF16 passes, 1,664 B |
| --- | ---: | ---: | ---: |
| Convolution → SiLU | 128 | 46 / 22 | 399 / 292 |
| Convolution → SiLU | 256 | 31 / 0 | 396 / 38 |
| Residual → SiLU | 128 | 26 / 14 | 380 / 287 |
| Residual → SiLU | 256 | 21 / 0 | 379 / 16 |

The exact pass counts at 1,536 B agree with the prior enumeration.
Both held cuts have a feasible exact static choice at 1,664 B and
388 worst-row model ticks. The weights-only bounds certify zero
masks at either budget, even before rounding and even with all
pair overlaps. With explicitly evaluated panel responses, even
the independent sum passes the pre-round limit for every local
candidate. Grouping those exact responses adds no pre-round
admissions. Within this test, selecting the direction of each
realized response has greater value than modeling signed
cancellation between responses. This compares two specific
certificates and does not establish a lower bound for every
possible norm-based approximation.

Cancellation is still present. Across accepted masks at 1,664 B,
the held convolution and residual cuts have negative cross terms
at 2,640 of 4,864 and 792 of 2,048 mask-site pairs, respectively.
The denominator counts mask-site pairs, not independent samples.
The BF16 cast removes 358 and 363 pre-round passes on the held
cuts at 1,664 B. That loss persists with exact pre-round
perturbations, so estimating their total length alone cannot
substitute for evaluating the finite output contract in this
replay.

The paired weight bound does not justify a runtime observer or
accelerator modification here. Reopen this branch for a
specific cheaper statistic that retains response direction or
rounding-threshold information at the decision deadline. Compare
it to the feasible static masks after charging observation and
retention. The holdout changes spatial resolution on the same
clip. This study measures two cuts and one N128 slice per cut,
no end-to-end video quality or accelerator execution time.

## Reproduce

Run `python3 scripts/ltx_panel_error_certificate.py --output result.json`
with the pinned NumPy and the inputs used by the connected replay.
The [bounded CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50627589752)
records the sparse checkout and checkpoint ranges. Its source is
tagged `snapshot/ltx-panel-error-certificate-20261220`. The adjacent
JSON records both budgets, grouping, exact feasible mask IDs,
timing summaries and the pre-round cross-term counts.
