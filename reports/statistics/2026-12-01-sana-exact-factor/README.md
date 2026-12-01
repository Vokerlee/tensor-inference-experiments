# Exact factor-normalized A8 Winograd: complete SANA pilot

One native 1024 input, matched 24-layer scope, W7/POT and the explicit native GEMM backend. Factor-normalized selected execution, its direct comparator, the older fixed-five selected path and its direct comparator all produce byte-identical complete raw and image arrays. The native reference matches the original capture. The independent audit verifies 96 changed calls and six exact-array contrasts.

The new selected path issues 98,616,255 vectors versus 98,798,429 for fixed-five and 116,640,752 for direct equal-code reuse. The incremental saving over fixed-five is only 182,174 vectors (0.1844%). Exactly 132,484 selected row/K/N groups use factor extraction; other selected four-product rows need no such division. Image PSNR remains 46.45859 dB because the encoded A8 arithmetic is unchanged.

This is a weak standalone optimization at this weight format. The extra range/parity scans, weight variants and routing can outweigh the small issue reduction. Common prepared-weight scale controls are separate experiments. The earlier two-dimensional F2 linear-scale baseline is still better in first-input work and pixel fidelity. Repeated-row structure after upsampling also requires comparison with known resize folding. No novel filtering identity, task-quality gain or hardware-energy result is claimed.

Reports, complete arrays, logs, manifests and independent audit tables are retained here. Reproduce with scripts/report_spatial_axis.py and the existing winograd-scale-formats capture archive.
