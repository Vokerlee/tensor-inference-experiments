# Stable state at a noisy execution cut

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49688557269) verifies exact linear state counts with a causal prefix and additive L2 error in the suffix observation. Given source `x`, the output is `Yx`, the suffix is `Fx + e`, and the retained linear summaries must be acquired from `Px`. The state is exact. The test form is `YᵀY − g²FᵀF` for an amplification budget `g`. Its positive inertia gives the minimum number of retained scalars if the form is nonpositive on the kernel of `P`. The independent audit classifies the cyclic spectrum, checks the five prefix cases and validates the local decoder records.

For a cyclic first difference `F` on 96 values and full prefix access, the exact minimum to recover the original vector is:

| Maximum L2 error amplification | Retained scalars |
|---:|---:|
| 1 | 31 |
| 2 | 15 |
| 4 | 7 |
| 8 | 3 |

A noiseless difference requires one scalar. If `Y` is the same difference instead of the original vector, the same suffix needs zero scalars at gain one or higher. Thus the receiving operator changes the required state even when the suffix stream is fixed.

A local alternative retains one exact sum per block, uses the internal differences to reconstruct offsets, and applies the retained sum to set the common offset. For 96 values in 16 blocks of length six, it uses 16 sums and attains gain approximately 1.932. The exact unrestricted optimum at that same gain is 15. More generally, at the path-Laplacian bound for a uniform block length the local construction uses the optimum number of scalars for odd block count and one extra for even block count. The check covers 40 block schedules, 1764 exact reconstructions and 34 even-block cosine witnesses.

The archive covers 96 cyclic threshold cases and five prefix cases. Four corruptions were rejected. The checks concern real linear maps, exact prefix summaries, additive suffix noise and L2 amplification. They do not measure finite-state rounding error, physical data movement or neural task accuracy. The complete results are in the [indexed archive](index.json).
