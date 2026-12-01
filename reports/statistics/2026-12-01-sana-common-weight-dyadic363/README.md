# Common post-block weight scales: dyadic363

Complete SANA matched 24-layer replay on one native 1024 input. Prepared weight scales are shared across the three spatial tap planes and applied after each reconstructed physical K block. Direct and selected paths use the same boundary. The selected factor/five/direct path preserves complete raw and image arrays byte for byte against its fixed-A8 direct comparator. The independent audit verifies the native capture, 48 changed calls, added scalar-scale work and two exact-array contrasts.

Selected work: 98,818,832 vectors. Image PSNR versus native: 48.36801984 dB. All input/weight choices and scale storage are recorded. Linear scales and the range42 code bound are existing numerical baselines, not new quantization mechanisms. No activation calibration is performed.

The earlier W7/POT axis path gives 46.45859 dB and 98,798,429 vectors. The strong two-dimensional F2 linear-scale control gives 52.68982 dB and 62,423,040 vectors on this same first input. Different source transformations/grouping prevent attributing the remaining gap to weight scaling alone. Product/quality comparisons do not account for different buffer schedules or prove hardware-energy dominance. No population or task-quality result is claimed.

Immutable reports, logs, complete arrays, manifests and audit tables are retained here. Reproduce with scripts/report_spatial_axis.py and the existing winograd-scale-formats capture archive.
