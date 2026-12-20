# A panel-local LTX precision decision before the write

The [position-dependent replay](../2026-12-20-ltx-spatial-precision-masks/README.md)
found an offline per-site solution at 1,536 B and 394 model ticks
after charging a mask line. It used the whole field to decide.
This comparison asks how much of that result a decision at the
current panel can recover.

## Information and service

Use the same two LTX cuts, pinned N128 weights and source fields.
Keep the SiLU 1/32 absolute and Conv3D 1/256 relative RMS allowances.
Constrain the action menu to one raw panel among the seven
eligible positions, with E4M3 on the others and the final exact
panel unchanged. During ingress, the first eligible panel whose
score reaches the threshold uses the wide slot. If none reaches
it, the seventh uses it. Earlier writes are final. The numerical
score reads only the stored source and trial E4M3 values of
the current panel. Neither the full row inverse, the output norm,
nor later panels are visible to the decision.

The local score compares squared reconstruction error with
squared input energy. The weighted score multiplies the same
estimate by a compiled coefficient. That coefficient sums
squared outgoing convolution weights for the current channel
panel, combining repeated taps to a given output before squaring.
Normalize by the mean panel coefficient at that position. The
table reflects temporal and spatial boundaries. It is an influence
proxy. It does not certify the convolution error after the
nonlinearity, BF16 rounding and overlapping contributions.

The main model charges three vector passes per inspected panel
at 32 lanes/tick. This accounts for a trial conversion and
comparison even if a panel stays raw. A weighted comparison adds
one scalar tick with its table entry available. Both policies
reserve the inherited 32 B mask line and its three ticks of
decision, write and read service. An optimistic comparison
eliminates the additional panel-observation work and keeps the
mask line. The existing per-row lifetime ledger checks capacity.
Choose one threshold for each observer and cut on the 128
capture from the same declared menu. Rank by capacity violations,
then receiver violations and modeled time. Freeze the result
before the 256 test. Use the same reconstructed value for every
consumer of a site and directly re-execute the following convolution.

The offline reference has a larger mask menu and advance knowledge.
The 1,664 B fixed plan uses the same output contract and was
faster in the parent comparison. A recovery decision after
discarding a raw panel needs a replayable source. As a price
control, keeping a raw backing copy for every position adds
262,144 B of writes for each 256 cut. At 32 B/tick this takes
at least 8,192 ticks of DMA service, before paying for any reread
or recomputation. This is a conditional backing requirement when
no other exact source remains accessible.

## Results

The 128 rule selects a threshold of 0.0008 for both scores
on both cuts. All 320 modeled positions meet the SiLU
allowance and fit in 1,504 B including metadata. The
convolution outcome differs.

| Cut | Resolution | Local score failures | Weighted score failures |
| --- | ---: | ---: | ---: |
| Convolution → SiLU | 128 | 2 / 32 | 2 / 32 |
| Convolution → SiLU | 256 | 6 / 128 | 6 / 128 |
| Residual → SiLU | 128 | 0 / 32 | 0 / 32 |
| Residual → SiLU | 256 | 5 / 128 | 4 / 128 |

The worst modeled row takes 393 ticks in every reported
case. The charged work fits between ingress events, so the
optimistic free-score control has the same time and choices.
The weighted rule's last wide decision is at tick 192 at
most. It chooses before the seventh write even when it
defers the decision to that panel. The weight proxy changes
the chosen panel and reduces the number of violations on
the held residual by one. These choices do not certify
the downstream error, even with no panel-observation cost.

The compiled weights have 18 distinct position classes in both
geometries. These can be selected by known temporal and spatial
boundary position. Even fitting the threshold retrospectively
on 256 leaves at least six violations on the convolution cut
and four on the residual cut for either score. The extra fit
changes neither the available formats nor the computation.

For a separate information control, restrict the parent offline
coordinate search to exactly the same seven one-wide masks.
The search finds a verified witness at 1,504 B and 393 model
ticks on the convolution cut with zero violations. It leaves
one violation on the residual cut under the same restriction.
The search is a witness on the first cut and is incomplete on
the second. The earlier less restricted offline menu reaches
zero on both at 1,536 B. The local-score limitations therefore
persist even when the action menu is sufficient on the first cut.
The stronger static 1,664 B control still meets both observed
contracts at 388 ticks in its original replay.

The decision uses only one panel's input and an influence proxy.
It leaves the nonlinear receiver's scale and the interactions of
errors across overlapping source positions outside the observed
signal. The results test one specific early score and action
menu rather than the feasibility of all causal policies.
Only one N128 output panel on each convolution is checked and
the two resolutions share the same source media and timestep.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/ltx_causal_mask_observer.py --output result.json
```

[Results](result.json) preserve the controls and the selected
thresholds. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50619111303)
used source snapshot `snapshot/ltx-causal-mask-observer-20261220`.
