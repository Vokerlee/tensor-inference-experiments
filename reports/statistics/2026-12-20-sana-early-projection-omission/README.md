# Early modulation and whole-panel projection omission in SANA

The [DINOv3 paid projection case](../2026-12-20-attention-paid-value-source/README.md)
can omit a whole producer panel if every exact downstream
contribution is zero. This replay transfers the question to
a different graph. In the archived SANA-Sprint block, the
timestep modulation vector is computed before GLUMBConv.
Its coordinatewise gate multiplies the final pointwise
projection, then the result is added to a skip and rounded.
The gate is available before projection, while the error of
omitting the projection depends on that gate, the projection
and the rounded receiver.

Use the 896 rows from all 56 calls in the
[existing capture](../2026-12-02-sana-causal-projection-risk/README.md).
The two calls per block are the earlier and held cases of the
same recording. Source, gate, skip and native projection
words are checked against the BF16 lattice. The 1,152 output
channels are arranged in nine contiguous N128 panels. The
declared receiver computes the BF16 product and BF16 sum,
with FP32 intermediate arithmetic, as in the
[archived continuation audit](../2026-12-20-sana-skip-continuation-budget/README.md).
Check exact zero and the 1/128 and 1/256 row error allowances
relative to the skip norm. These are local receiver budgets.
They do not certify downstream inference quality.

## Controls

1. **Exact gate and future oracle.** Count complete zero-gate
   panels. Separately test every possible zero-fill omission
   with the actual projection after its original gate and
   final rounded addition. For a given row and equal-size
   panel actions, choose the largest number of omissions
   whose summed squared errors fit the budget.
2. **Optimistic early observers.** Give the compiler the
   smallest sampled per-channel magnitude ceiling across both
   calls for each block, or the largest observed ratio of
   native projection magnitude to the source L2 norm. The
   latter is rounded slightly downward before use. These are
   lower floors on what a covering constant or L2-derived
   projection envelope would have to allow, even if the
   true weight bounds were available. They serve as optimistic rejection controls. Deployment would
   require validated covering bounds. Before selecting a mask, evaluate
   the largest possible error in each independent coordinate
   at the two signed endpoints allowed by the optimistic
   BF16 magnitude cap. This tests that form of observation
   without confusing it with the true output of the projection.
3. **Fixed specialization.** Fit a shared omission mask to
   the earlier call and apply it to the held call. Also
   give a post hoc fixed mask access to both sets of rows.
   The alternate substitute uses the earlier rows' mean
   projection vector, stored in BF16. Apply the actual held
   gate and rounded sum. Replay a mask chosen from the
   earlier rows, and separately let an oracle choose the
   held row's mask for that already fixed substitute.
4. **Granularity diagnostic.** Count whether a row can omit
   at least one aligned group of 32 or 64 output channels
   using full knowledge of the actual projection. Those are
   diagnostic groups. The declared N128 array would require another mapping to
   translate these omissions into issue savings.

Every zero-fill comparison assumes only the declared residual
reader. A separate exact reader of the raw projection would
restrict those omissions further. None of the observed output
substitutes is used as input to the captured model.

## Results

The gate has 448 zero lane instances across all rows, with
no complete N128 zero panel. The actual rounded receiver has
no exactly unchanged panel under zero fill, including when
compared bitwise. At each tolerance, the fixed and flexible
zero-fill modes omit zero N128 panels. This includes the
oracle given the actual future projection. Even the most
favorable row needs a budget of **1.352% of the skip norm**
to omit one N128 panel. The tested tolerance of 1/128 is
0.78125%. The optimistic constant and proportional norm
observers also omit zero panels. The early blocker is the
size of the omitted contribution, so changing the observer's
service rate alone cannot give this action a work saving.

The static prototype omits zero panels on its earlier calls.
Even an oracle choosing its mask after seeing the held rows
cannot omit an N128 panel under either budget. This is a
check of the fixed mean substitute, with no exclusion of
other models of the projection. A native output-column
swizzle or a different producer could also change the
considered action menu.

| Output group | Rows with one admissible zero fill at 1/128 | At 1/256 |
| --- | ---: | ---: |
| 32 lanes | 93 / 896 | 0 / 896 |
| 64 lanes | 0 / 896 | 0 / 896 |
| 128 lanes | 0 / 896 | 0 / 896 |

This gives a receiver-side counterexample to transferring
the DINOv3 omission mechanism simply because a gate is early.
The compiled N128 panel action can be eliminated from this
tested candidate menu before port or observer implementation
work. Reduced precision remains a separate physical decision.

## Reproduction

[Hosted replay 50692542158](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50692542158)
used Python 3.12.16 and NumPy 2.5.4 and produced [result.json](result.json).
The script verifies the capture and source digests and keeps
each block's two calls distinct.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_sana_early_projection_omission.py --output /tmp/result.json
```
