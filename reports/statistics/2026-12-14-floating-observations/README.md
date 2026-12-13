# Finite representation observations and packet values

Frozen source `6cb2722fe0228166178b48742e2de1610d4cd178`, tag
`research/floating-observations-source-20261214`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49175940542)
passed on its first execution, including the independent auditor.

The capsule retains every checked source and answer, not only aggregate counts:

- 14,850 signed normalized FP8 query cases, including zero; the finite quotient
  uses power-of-two scale symmetry and separately justified tails.
- All 65,280 finite BF16 words, including signed subnormals, at two fixed
  tolerances: 130,560 observer states.
- 200 block queries, 160 restriction checks and 1,366 ordered source words under
  unit-price and nonuniform-price packet models.
- Eight boundary contracts and six rejected evidence corruptions.

[evidence.zip](evidence.zip) contains six complete JSON members, including
`audit.json`. [manifest.json](manifest.json) binds their hashes, all eight
source files and the frozen protocol digest. [hosted.log.gz](hosted.log.gz)
preserves the complete job log. ZIP size is 217,088 bytes; uncompressed members
total 1,787,635 bytes. No models or extra packages were downloaded.

The independent [auditor](../../../scripts/audit_floating_observations.py)
decodes FP8 bitfields and evaluates nearest finite values without importing
the proposed observer or producer. Its small packet oracle enumerates plans.
It confirms the deliberately incomplete covered-only integer profile refuses
a missing saturation query: equal retained profiles can have errors 0.5 and
0.25. It also confirms four adaptive versus six fixed-pair logical issues in
the constructed `ABBAAB` example, even with both FP8 formats available.

These are exact representation and declared additive-cost checks. They do not
verify native casts/FTZ, accumulator behavior, physical command legality,
hardware speed/energy, neural quality/prevalence, a causal optimal emitter or
the general mathematical proofs. Later observer refinements are outside this
frozen source. CPU verification times are not target-device measurements.
