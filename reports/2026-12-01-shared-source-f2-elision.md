# Shared-source F2: exact plane elision, limited whole-request scope

## Numerical result

Five nearest2/3x3 SANA DC-AE upsampling convolutions are replaced while other
decoder operators remain native. One original-pixel INT8/G32 source is
reconstructed before each block so its convolution and shortcut share the
same changed values. F2 transformed operands and prepared weights use INT8
with one scale per physical K256 group. Source scales are current maxima
rounded to powers of two; no activation calibration is performed.

Four previously captured inputs are reused. Dense F2 and guarded plane
elision produce **byte-identical per-input raw/image containers** for every
input. When replicated copies remain equal, seven of sixteen F2 planes are
zero; the elided path executes the other nine. A violated support guard would
reject forced elision or use the dense AUTO fallback.

| Case | Image PSNR to native reference, dB | Partial-vector issue ledger |
|---|---:|---:|
| Native convolution with shared INT8 source | 47.893524 | not counted by this F2 ledger |
| Shared INT8 source, dense INT8 F2 | 42.419891 | 48,234,496 |
| Shared INT8 source, nine-plane INT8 F2 | 42.419891 | 27,131,904 |

The latter two share the same source, weights, quantization and inverse
arithmetic. Their 43.75% issue reduction is an exact matched comparison.
The additional fidelity loss relative to native convolution changes both
weight representation and convolution arithmetic; it cannot be attributed
to elision. Integer products are numerical oracles using BF16 operands and
exact FP32 accumulation of the bounded integer dot products, not a measured
native INT8 hardware implementation.

The full sixteen-plane floating input transform and operand quantization are
still performed in this implementation. It therefore does not implement a
reduced original-grid feeder, nor demonstrate that the support guard, packing
and inverse transformations cost less energy than the omitted array work.

## How much work is actually covered?

The existing complete-request SANA profile uses one text encoding, two
denoising steps and one 1024x1024 decode. Its counted matrix/convolution work
is 5,922,664,650,240 MACs. The five selected upsampling convolutions account
for 889,058,230,272 MACs: **15.0111% of the request** and approximately
21.25% of decoder matrix work. The scope ledger retains the exact shapes,
profile hash and physical K128/K256 issue formulas.

For `M` original positions, `C` input channels and `O` output channels,
expanded nearest2/3x3 convolution has `36 M C O` MACs. Established phase
folding has `16 M C O`; support-pruned F2 has `9 M C O`. Across these five
blocks, the incremental arithmetic reduction beyond phase folding is only
**2.9188% of original complete-request MACs**. Phase folding is an algebraic
comparator here, not a new quality-matched integer implementation.

These are MAC and conditional interface counts, not energy, latency or a
complete accounting of vector operations. They prevent treating a large
local reduction as a dominant whole-model saving. Keep support-preserving
producer quantization as a useful subtopic and baseline; the present evidence
does not justify it as the sole PhD contribution. General convolution source
formats, retention and lightweight live control remain separate questions.

## Reproducible evidence

Numerical source is clean commit
`cbf19f8f48bafe2da30a6f1c20fdcb0e3f3c2f67`; engine unchanged at
`9c2c28692c37680d9707e3f3c601418af67579ce`. The immutable archive
`statistics/2026-12-01-shared-source-f2-elision` contains one report and 19
logical attachments: 16 per-input raw/image containers, captured inputs,
their manifest and the log. Identical containers are deduplicated.

Independent audit verifies 16 declared source hashes, output metrics and
BF16 image conversion, 60 source calls, 40 F2 convolution calls, source-byte
ledgers and K/N issue tails. Fresh restoration and numerical re-audit reproduce
the case CSV byte for byte. All four dense/elided container hashes match.
Source operands are not archived, so source diagnostic statistics cannot be
independently reconstructed from the final outputs alone.

```sh
.venv/bin/python scripts/sana_shared_source_pilot.py \
    --inputs results/decoder-inputs-holdout-20261123 --count 4 --bits 8 \
    --f2-mode off --f2-mode on --output results/shared-source-f2-reproduction
.venv/bin/python scripts/report_shared_source.py \
    --archive reports/statistics/2026-12-01-shared-source-f2-elision \
    --output results/shared-source-f2-independent-audit
```

The source bundle can be restored using the evidence archive helper. Original
reference outputs match captured values exactly. Reused inputs and PSNR do
not establish independent generation quality, and no CUDA time is interpreted
as target-chip time or energy. Skipping known zeros and nearest2 folding are
established components; this result does not establish novelty.
