# Source-L1 live format gate

This comparison baseline selects INT4 or INT8 independently for each original
pixel and group of 32 channels. For original group `x`, its INT4 reconstruction
`q4`, and one global integer policy parameter `p`, select INT4 when
`2^p sum(abs(x-q4)) <= sum(abs(x))`; otherwise select INT8. Scales are current
power-of-two maxima scales; neither activation calibration nor a receiving
matrix multiplication selects the format. Zero groups select INT4. Channel
tails are padded and charged. FP32 statistics are a numerical reference, not
an exact-arithmetic guarantee.

Both internal readers of an upsampling block receive the selected reconstructed
input. Replication happens after this decision, preserving equality of repeated
copies. The criterion bounds relative source-L1 distortion only; receiving
weights, cancellation, nonlinearities and graph error propagation can change
its relationship to final output quality. Fixed global `p` values are explicit
experiment parameters, not a claim that one threshold works for every model.

The software reference computes both candidates for vectorization. Its ledger
separates that work from a possible conditional encoder: one INT4 candidate
scan and an INT8 re-encode for rejected groups. A proposed implementation needs
at least 64 bytes of original BF16 data retained per simultaneous G32 group,
plus candidate/state storage and latency-dependent buffering. Max, absolute
value, subtraction, reductions, shifts and comparison require hardware. No
cycle or energy advantage is inferred from this Torch implementation.

Count INT4/INT8 payload, INT16 scale exponents and one mode bit per group,
with a bitmap byte tail per tensor. Logical bytes do not establish physical
transaction savings: packing, per-plane tails, ports and bank layout still
matter. Storage precision does not establish a new array K mode or INT4
throughput. Convolution weights and arithmetic can remain native while testing
the source codec in isolation.

Online format selection already has hardware prior art, including FGMP.
Quantizing before expansion and duplicate consistency are established by
MicroQonv. This simple unweighted L1 rule is a control for subsequent
producer/transform-aware selection, not a standalone novelty claim.
