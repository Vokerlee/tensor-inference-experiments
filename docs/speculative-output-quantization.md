# Speculative output encoding with exact-bin acceptance

The oracle encodes finite FP32 vectors into symmetric INT4/INT8 with the
smallest power-of-two scale covering their maximum magnitude. An all-zero
vector uses exponent zero. This is a declared baseline, not a new quantizer.

For limit Q and predicted exponent e, a nonzero vector has exactly this bin
when every magnitude is at most Q*2^e and at least one exceeds Q*2^(e-1).
Two constant-threshold reductions can therefore validate speculative codes.
Overflow alone cannot reject an unnecessarily wide bin. Misses recompute the
maximum and encode again from preserved FP32 values. Accepted codes match
the baseline; this does not imply equality to the unquantized model.

`speculative_output_quantization.simulate` uses only previously retired scale
state for each explicit stream. Its event model prices guard latency, replay
latency/initiation interval, ordered retirement, source cadence and bounded
raw storage. Full buffers stall input. Raw values remain until retirement,
including hits blocked behind misses. The separate replay path is explicit;
sharing arithmetic or memory ports needs an additional resource model.

Reported raw payload excludes metadata, encoded queues, tags and circuit
overhead. INT4 codes use byte containers in this software oracle. Cycle inputs
are assumptions, not CUDA/CPU timings or measured accelerator parameters.
A reduction in max searches can coexist with more encoding work and stalls.
Compare a current-max baseline using the same buffer limits and source cadence.

[PsumQuant](https://proceedings.mlr.press/v306/hwang26a.html) already predicts
live partial-sum scales with calibrated projections and accounts for max-tree
delay storage. This experiment instead checks exact acceptance against a
chosen quantized baseline. Prediction, speculative execution and reductions
are established components; novelty and physical cost remain to be evaluated.
