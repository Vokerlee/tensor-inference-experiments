# SANA one-axis controls with matched 24-layer scope

One native 1024 input, fixed K256/N128, W7/POT, M1024; the RGB output layer stays native to match older two-dimensional controls. Five-product and equal-code-reuse direct outputs match byte for byte: 98,798,429 versus 116,640,752 vectors, 46.45859 dB image PSNR. Hybrid-min7 and original four-product-min7 outputs likewise match: 97,150,263 versus 118,363,458 vectors, 46.34245 dB. The older four-product fallback does not exploit the stronger equal-code reuse baseline.

The existing two-dimensional F2 linear-scale control on this same first input gives 52.68982 dB and 62,423,040 vectors. It is better in both measured pixel fidelity and product work. Quantization groups, source transforms and weight scales differ; the comparison does not isolate a single cause. No winning SANA policy, novel filtering identity, population/task quality, hardware timing or energy is established.

The independent audit verifies the native capture, 96 changed-layer call ledgers, all per-input and aggregate arrays, and four exact-array contrasts. The four-input capture is supplied by the existing winograd-scale-formats archive. Reports, logs, full outputs, hashes and audit tables are retained here. Reproduce with scripts/report_spatial_axis.py and that reference archive.
