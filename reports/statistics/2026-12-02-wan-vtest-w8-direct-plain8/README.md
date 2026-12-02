# vtest: w8-direct-plain8 native control

Complete9-frame256x256 Wan2.2 decoder control, with90 changed convolutions and28 encoded-history layers. Source encoding, receiving and matrix products use the explicit native engine; remaining graph operations retain their original implementations. Fixed A8/W8, producer class12/G128 and tap-major K256/N128 are recorded in the source report.

The full output arrays and execution log are archived. Source revision `ec810759d37c172369112fab59ea101f5f5dc3bb`, engine `8fbecbeac946c262f0303931fe53df7490d1ae18` and exact shared-library SHA256 identify the numerical implementation. Pixel PSNR against the unchanged native decoder is 46.88458408dB. Inputs are a short existing real video clip, not a generative task-quality benchmark.

The source9 control is a fixed five/direct baseline; the W8 ordinary-cache control forces direct products with equal-code reuse. Reference geometry, source closure, complete-array metrics and owned-state ledgers are independently checked when this capsule is used by `scripts/report_affine_decoder.py` alongside its matched affine replay and the original native capture. Restoration into a fresh output directory passes. Array bytes, counters and capacities are preserved; they are not target-chip cycles, physical memory transactions or energy. A8/W8 is a proposed integer matrix mode, not the existing FP8 contract.
