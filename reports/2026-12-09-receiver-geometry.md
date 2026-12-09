# Contiguous receiver-group geometry in preserved DINOv3 activations

At four groups of64keys, the median largest group radius is0.483/0.484 of
the complete256-key block diameter at256/512px. Contiguous grouping therefore
leaves a broad worst-coordinate range on these captures. Its usefulness for
an error bound still depends on the associated probability errors; this
geometry observation alone does not measure certificate rejection.

The pinned model, image and native trajectory are those of the
[existing probability/value capture](2026-12-04-attention-mass-transfer.md).
This replay reads V, rather than attention outputs, and runs no model.

| Image size | Complete256-key blocks | Groups | Median max radius / diameter | Median squared norm removed by group means |
| --- | ---: | ---: | ---: | ---: |
|256|72|4|0.4831|0.1564|
|512|288|4|0.4841|0.1753|
|256|72|8|0.4549|0.1910|
|512|288|8|0.4722|0.1851|

None of these360blocks has all group radii at most one quarter of the block
diameter, for either four or eight groups. This does not exclude other
orderings, tighter probability-dependent information or other models. A
reordering would need its own preparation, traffic and mask accounting.

The radius uses the L-infinity distance from each group's coordinatewise
midpoint; the diameter is the largest coordinate range of the entire block.
Squared-norm removal uses group means and measures a different property.
A reduction in squared norm does not establish a comparable uniform-box gain.

There are64active value channels. A128-column output panel would have64
padding columns; this shape observation is not a cycle or energy result.
Only full256-key blocks are included; each capture has five remaining keys.
The1440records repeat360blocks under1/2/4/8groups and come from one image,
so they do not establish population behavior or video-model quality.

[All records, provenance and replay instructions](statistics/2026-12-09-receiver-geometry/README.md)
are preserved without copying the input tensors again. The modular profiler
requires only the existing pinned NumPy dependency.
