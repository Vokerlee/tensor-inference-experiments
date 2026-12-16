# Causal FP8 exception descriptors on retained LTX panels

Use the 320 archived LTX vectors and the same three affine fixtures as
the [post-SiLU retention screen](../2026-12-16-ltx-silu-retention).
There are 2,240 delayed N128 panels. This experiment targets the
header-dependent contribution to the FP8 error observer, after the
[bit-residue study](../2026-12-16-ltx-residue-observer) established
the exact format error. It models BF16 source, a covering power-of-two
E4M3FN header and the sign-only SiLU derivative certificate. It assumes
the sign and affine weights for that observer are available.

## Bounded exact observer

First accumulate the natural four-bit significand error, independent
of the still-pending FP8 header. As the subnormal grid becomes coarser,
a lane needs correction only once the distance to the natural-grid
nearest point increases. Let `j` be its natural-grid nearest-even
index and `h0` its natural-grid shift relative to the BF16 unit.
The first increased squared loss is at shift `h0 + ctz(j) + 1`.
If the natural nearest is tied, the even index also survives the
most coarsening of the two nearest indices. This gives a tag before
the final header without trying candidate scales.

Keep the K earliest tags, with deterministic lane order for ties.
Keep the minimum omitted tag as an overflow witness. If no omitted
tag fires at the final header, only the retained active entries
need correction. If one does, either audit a full-panel replay or
exclude FP8 and choose from the remaining causal precision menu.
As a control, an earlier tag fires as soon as the subnormal grid
exceeds the natural grid, even if the actual error is unchanged.
The sign-only receiver ceiling and exact original energy match the
prior causal certificate. Native output encoding, replay source
availability and context readiness are unverified.

## Queue pressure and fallback

| Tag | Slots | Panels with omitted active tag | Late visits including 128 per replay | Queue insertions and replacements |
| --- | ---: | ---: | ---: | ---: |
| Grid changes | 2 | 66 | 9,164 | 17,839 |
| Grid changes | 4 | 3 | 1,298 | 32,270 |
| Grid changes | 8 | 0 | 930 | 56,175 |
| Squared loss changes | 1 | 120 | 15,685 | 9,693 |
| Squared loss changes | 2 | 21 | 3,211 | 17,876 |
| Squared loss changes | 4 | 0 | 589 | 32,664 |

Full recomputation visits all 286,720 lanes across these panels.
The late-visit count excludes the ingress tags, queue comparisons
and normal-significand error updates. Queue writes also exclude the
comparisons that found no change. Four slots are sufficient on this
archive, with a maximum of four active corrections on one panel.
The omitted-tag certificate remains necessary for new input. A
queue slot can use the original 16-bit word and seven-bit lane index
as a 23-bit conceptual descriptor if the tag is recomputed and the
weight is accessible by lane. Stored tags, alignment, parallel merge,
metadata and control add cost.

An exact first-loss queue with two slots and no replay disables FP8
on 21 overflowing panels. At post-SiLU RMS 1/32 this changes the
mean retained payload from 809.36 to 814.32 bytes in the identity
fixture. The periodic gain/shift fixture changes from 1,149.46 to
1,154.22 bytes. Their respective peaks stay at 1,030 and 1,411 bytes.
When allowed to replay, every queue capacity reproduces all prior
sign-policy selections. These byte and work counts separate observer
capacity from downstream retained payload.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49710366424)
rebuilds tags by searching exact dyadic grids, checks each active
threshold against the finite E4M3FN codebook, and verifies all
queue-pressure figures and format choices. No physical cycles,
area, energy or full network accuracy is measured.
