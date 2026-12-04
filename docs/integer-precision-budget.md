# Integer source-error decisions from fine INT8 codes

`scripts/integer_precision_budget.py` provides two candidate actions on fine
integer codes: a declared lower-width linear mapping and small-code zeroing.
It controls the additional reconstructed **source** change relative to fine
INT8 on the same current input. It does not bound the original floating-point
quantization error, receiving multiplication error or final network output.

For a group of 128 or 256 codes `f` in `[-127,127]`, linear mode uses
`c = RNE(f*L/127)`, where `L = 2^(b-1)-1` for the declared coarse width `b`.
This fixed table deliberately avoids the carry bit needed to preserve a direct
coarse query from the original floating-point source. Both scales use the same
current maximum and upward FP32 conversion; their rounded values must be finite
and normal. The fine integer representation is the permitted fallback.

Define `r = 127*c-L*f`, `S = sum(r²)`, `T = sum(abs(r))`, and `F = sum(f²)`.
Since `abs(r)<=63`, the code-only moments are small unsigned integers. An
upward scale-error allowance yields

`||s_b*c-s_8*f||² <= (s_8/L)² U`,

where `k = 22-ceil(log2(254*L))` and
`U = S + ceil(T/2^(k-1)) + 1`. Set `U=0` when `F=0`.
For same-scale pruning, zero codes whose magnitude is at most the declared
threshold and use their exact removed squared-code energy as `U`, with `L=1`.

For a relative incremental tolerance `2^-j`, the sufficient decision is

`U * 2^(2*j) <= L² * F`.

The current scale cancels. Observation uses integer lookups/reductions;
selection adds a shift, constant multiplication and comparison. Linear mode
needs three reductions (`S,T,F`); pruning needs removed and total squared energy.
`U` fits 20 bits and `F` fits 22. The implementation packs both into six bytes
per group, including six zero padding bits. This is actual NumPy packing,
not an implemented banked reader. Table ports, reduction bandwidth, producer
range readiness, buffers and group latency still require cost accounting.

## FP32 reconstruction boundary

A real-source bound can fail at equality after storing the reconstructed
operands in FP32. With `fp32_store_guard=True`, selection replaces `B=L²F` by
`B-ceil(B/8192)`. This reserves `2^-13` of the squared budget using only integer
arithmetic. For ordinary FP32 unit roundoff `u=2^-24`, the triangle inequality
gives `r_store <= ((1+u)*r+2u)/(1-u)`, where `r` is the real relative change.
The reserve covers all supported tolerances from `1/4` to `1/256` when nonzero
fine and candidate products remain normal and finite. Overflow, subnormal
products, different rounding and later matrix arithmetic need separate models.

An exact-rational test exhibits a pruning case at budget equality whose FP32
reconstruction exceeds the unguarded budget. Another checks the guard inequality
for every supported tolerance. This guard concerns the source store, not a
certificate of complete inference or a target instruction implementation.

## Whole-model numerical screen

The [ConvNeXtV2 evidence](../reports/statistics/2026-12-04-code-budget-vision)
includes pretrained whole-network outputs, cheap uniform/periodic controls,
selection masks and independent metric/inventory audits. Only MLP Linear
activation operands change; weights remain FP32. The CPU oracle reconstructs
values for Torch and retains original tensors, so it establishes no low-bit
execution, source-traffic reduction or hardware energy saving.

The experiment is also a negative control: combining individually acceptable
actions can alter final predictions, and a local source norm guarantee does
not ensure final quality. Compare preserved outputs and hardware-supported
formats before interpreting a selected precision fraction as a benefit.
