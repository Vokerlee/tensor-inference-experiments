# Source-free bounded-error BF16 cache expansion

Frozen source `7dc883c68279517d1cfa172c80f967f91b88efb7`, tag
`research/bf16-expansion-source-20261214`.
[First successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49200804886),
job `151357672023`. Six interface contracts and the independent bitfield audit
passed on the first attempt. No local numerical execution was used.

## Checked contract

The immutable coarsest-safe FP8 carrier can emit actual finite BF16 operand
words without the original source tensor. Exact exponent/format conversion and
clipping at the finite BF16 endpoints preserve the **same original absolute
source-error allowance**. Gradual subnormals are included; output zero signs
are identified. This is approximate BF16 fallback, not recovery of source bits.

The gate expanded 531 retained groups from the
[previous immutable seed](../2026-12-14-safe-retargeting/README.md), retained its
one initial FP8 refusal as original raw BF16, and added three dense 128-value
groups: **535 group records, 534 expanded FP8 groups and one raw group**.
All 44 changed source values stayed within their original allowances. One
carrier exceeded the finite BF16 range and was clipped correctly, without an
overflowing FP32 intermediate. Four prescribed evidence corruptions were
rejected: output word, recorded error, missing group and dense source.

In the new dense example, adjacent groups have no common admitted FP8 format.
They nevertheless expand to BF16 with their original values exactly in this
constructed family. Cached value payload is 384 bytes versus 768 source bytes;
the emitted BF16 LHS payload remains 768 bytes. Headers, framing, packing,
initial encoding, decoder ports and temporary buffers are additional costs.
There is no demonstrated capacity spill, speed or energy gain from this count.

## Complete evidence and reproduction

- [evidence.zip](evidence.zip): all new group outputs and exact errors, new dense
  sources/headers/carriers, interface outcomes, source hashes and independent
  oracle answers. Six members, 18,856 compressed bytes / 1,475,631 raw bytes;
  SHA256 `04b06f9602864da3e593bc7434cb9dc59bf4814483396493495c2b4efbed9c94`.
- [manifest.json](manifest.json): source/tag/run bindings, eleven dependency
  hashes, member hashes, audit scope and verification resources.
- [hosted.log.gz](hosted.log.gz): complete hosted log, including the full capsule.

Original seed sources are referenced by record/group and immutable capsule hash;
the earlier ZIP is not duplicated. This gate does not repeat its FP8 queries.
The pinned sparse workflow
[`bf16-cache-expansion.yml`](../../../.github/workflows/bf16-cache-expansion.yml)
runs the contracts, producer and independent auditor with standard-library
Python 3.12.16 on bounded hosted CPU, without models, packages or artifacts.
The auditor imports only older bitfield oracles, not the new encoder/expander.

CPU wall times 1.19/1.20/1.12 seconds and peak RSS 17,640/25,192/50,152 KiB are
verification resources, not accelerator timing. General proofs are not machine
checked. Native casts/MACs, flush-to-zero behavior, GEMM results, task quality,
performance and energy were not tested. Correct original encoder state is
trusted; evidence corruption detection is not runtime authentication. An
arbitrary later clipped FP8 output need not be exactly BF16-representable.
