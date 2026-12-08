# Coherent affine source-range comparisons

Complete per-row ranges, codes' identities, scales, centers and source errors
for the same deterministic12 frozen operators. This is a source-only numerical
screen; receiving products and changed complete-network outputs were not run.
No models or output arrays are included.

- [Statistical payload hashes](index.json).
- [Power-of-two controls](results/coherent-affine-source-screen-20261208/report.json.gz).
- [Separate exhaustive arbitrary-scale oracle](results/coherent-affine-arbitrary-private-20261208/report.json.gz).
- [Source reconstruction and center-rule verification](results/coherent-affine-arbitrary-private-20261208/verification.json.gz).
- [Continuous-radius lower-bit ceiling](results/coherent-affine-arbitrary-private-20261208/ceiling.json.gz).
- [Supplementary prototype hashes and provenance limits](prototype-sources.json).

The main screen records clean source commit `f3eb23e2`. Supplementary scripts in
`source/` retain their original untracked-prototype provenance explicitly; their
results are not relabeled as clean committed executions. The oracle enumerates
65,025 center pairs per row and is **not** a cheap runtime algorithm. Its endpoint
optimality is not independently proved; all actual code reconstructions and
mean/midpoint center rules were checked. The separate continuous-radius bound
is covered by independent small-polytope tests in the main source suite.

To restore the exact source JSONs, use `restore_statistics.py` with this archive's
index and an explicit destination. Run the scripts from the experiments root;
source/prototype paths and original parents are recorded. Original frozen
capture arrays and pinned weights are prerequisites, not archive contents.

[Independent evidence and bounded resource audit](evidence.json) checks payloads,
historical source/prototype hashes and a conservative FP32 observer-rounding
allowance in the continuous lower bound. Original `ceiling.json` is retained
unchanged; its reported radius is superseded by this stricter allowance.
