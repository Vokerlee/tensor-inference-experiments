# Source-exact modes and restricted refinement cores

The first frozen hosted run passed295,680 complete computation profiles and
eight semantic damage tests. It verifies a boundary of a nonidentity precision
comparison rule: admitting source-exact coordinates changes which coarse
comparisons are universally safe. It also checks a restricted three-input
core construction under its original nonidentity premises.

## Complete cases and decoded contract

Sources range independently over the declared positive binary binade[1,2).
A precision p denotes nearest-even rounding with spacing2^(1−p), with endpoint2
allowed. There is no clipping, FTZ or reconstruction rounding. Source bits b
define the finite alphabet, so p=b is source-exact. These are logical
reconstruction modes, not an implemented mixed-format vector ISA.

| Case | Source domain | Receiver | Modes |
|---|---|---|---|
| A | All128² eight-bit source pairs | [[a,1],[0,1/32]],a∈{15,16,17,32} | (8,4),(2,3),(2,2),(8,8) |
| B | All16² five-bit source pairs | [[1,3],[0,1]] | (4,5),(3,5),(5,5) |
| C | All16³ five-bit source triples | [[1,1,0],[0,1,1],[0,1,0]] | All8 masks of3→4 upgrades |

All inputs, reconstruction codes, full reference/output vectors and squared
losses are retained. The producer uses Fraction products; the independent
auditor imports no producer code and uses integer RNE and full integer
matvecs. Units are1/128 for sources/codes,1/32 for coefficients,1/4096 for
outputs, and2^−24 for squared losses.

## Source-exact boundary

For case A, the fine mode is(8,4). The two columns below indicate whether
its receiving squared error is no greater than the comparator for EVERY
source in the declared finite domain:

| a | Against(2,3) | Against(2,2) |
|---:|:---:|:---:|
| 15 | No | No |
| 16 | Yes | Yes |
| 17 | Yes | No |
| 32 | Yes | Yes |

For a=17 and source(193,175)/128, the recorded losses in2^−24units are:

| Mode | Reconstructed input, in1/128units | Squared loss numerator |
|---|---|---:|
| Fine(8,4) | 193,176 | 1,025 |
| Adjacent second level(2,3) | 192,160 | 1,048,801 |
| Skipped second level(2,2) | 192,192 | 289 |
| Source-exact(8,8) | 193,175 | 0 |

The skipped mode's two input errors cancel in the first receiver row.
The second row keeps the receiver full rank. The source-exact first
coordinate and the receiver are identical across the comparisons; changing
the second coarse gap changes the source-uniform ordering statement.

The witness includes actual standard FP32 separate-product/add words in
forward and reverse orders, verified independently through exact integer
IEEE encoding. Static common-unit bounds certify exact products and partials
over the declared source/code box in that FP32 model. The observed reversal
therefore does not require accumulation rounding. This is not conformance
evidence for a nonstandard device.

In case B the second coordinate is source-exact in both modes. Fine loss
never exceeds coarse loss, although blindly retaining that column in the
old nonidentity row condition rejects the comparison. Restricting the error
support removes this false rejection. The nonidentity-only API rejects the
unrestricted source-exact request. If an exact coordinate itself coarsens,
that support restriction is no longer justified.

The scope records also demonstrate a false admission from a naive
zero-radius extension, even with a stronger identity-row test, on case A/a=17.
The invalid RNE tie example is actually recomputed here and has gap−4.
Earlier literal-only validation remains separately documented.

## Restricted core construction

For case C, a chosen mask is safe when its upgraded output never has larger
loss than baseline(3,3,3) over the complete source domain. The safe sets are
empty,{1,2},{2,3},{1,2,3},using1-based coordinates. Their largest union has
size3; minimum nonempty size is2. The intersection{2} of two safe sets is
unsafe.

The audited numerical-to-core thresholds reproduce these sets. For all five
partitions of three coordinates, all candidate group subsets and all
deletion-priority permutations, the known peeling procedure returns the
union of directly enumerated safe sets respecting that partition. All74
traces, cache identities and row-test/update counts are preserved.
This verifies the restricted construction; it does not test the separate
arbitrary-graph hardness argument or establish a new graph algorithm.

## Cost, limitations and provenance

Preparation pays coefficient reads, Gram products, hashing and exactness-bound
scans. The corpus records45,568 source-word reads; quantizer validation reads,
core gain-cache bytes and each trace's row tests/updates are retained separately.
No receiving products are hidden in the metadata/core test. Dense preparation
is not proposed as cheap per-input work, and no absolute task budget or
optimal action is supplied. Standard FP32 exactness does not establish a
native FP8 implementation: receiver reconstruction and supported operand
formats need their own contract.

The all-source-exact vector has zero decoded quantization loss. Selecting
every such upgrade is consequently a trivial safe solution; it does not
solve a minimum-cost selection problem. No neural prevalence, target timing
or energy reduction is measured.

- [Complete evidence and manifest](statistics/2026-12-15-mixed-exact-boundary/manifest.json).
- Source `6a85661a8aae89502ffdc13ec58a59cc01ae2834`;
  annotated tag `research/mixed-exact-boundary-source-20261215`.
- [First run49441326045](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49441326045),
  job152191214811,attempt1. Protocol and source hashes preceded the push.
- Capsule1,508,217bytes,12members,15,699,823uncompressed bytes;
  SHA256 `e7c4c15ad228d60794ff1771a510f2bc5ca87cd9071ec8af4023cf943946e1e4`.
- Standard hosted CPU/Python3.12.16 standard library; no models, packages,
  cache, uploaded artifacts or paid compute. Per-process CPU180s/wall210s/
  virtual memory512MiB; job10min; raw32MiB/ZIP2MiB. Full capsule precedes
  the compressed-size assertion. No local numerical execution occurred.

Producer CPU5.44s/wall5.49s/peakRSS18,544KiB; auditor CPU1.23s/wall1.24s/
peakRSS18,856KiB. These are different hosted tasks, not target performance
or a speed comparison.

Reproduce with Python3.12.16 using the producer's `--output` argument and the
auditor's positional directory argument; both take `--protocol-sha256` equal
to `26fe788ad2a0d0f6199d246f6540a858898ce42eb3e960158391b372aee66804`.
The bounded workflow contains the exact commands. General proofs, priority,
physical costs and full-network quality remain separate obligations.
