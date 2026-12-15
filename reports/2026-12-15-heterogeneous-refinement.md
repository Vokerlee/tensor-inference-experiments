# Heterogeneous source grids and subset precision refinement

The first frozen hosted run passed the complete declared finite corpus:
256,000 decoded computation profiles,20,512 adjacent joint coarse choices,
108,241 integer residual pairs and eight retained semantic damage tests.
It also verifies a full-rank example in which a joint precision upgrade is
universally non-worsening but neither possible first coordinate upgrade has
that guarantee. General proofs, scientific priority and native hardware
behavior are separate from this finite result.

## Numerical contract

For fixed receiver V and G=VᵀV, source coordinate i independently ranges
over its declared positive finite binary binade, with source unit dᵢ.
The fine rule is nearest-even rounding with spacing Δᵢ=2hᵢdᵢ, integer hᵢ≥1.
No clipping, flush to zero or native reduction is included. Only coordinates
in S change to a declared coarser quantizer; the others retain fine codes.
The candidate source-uniform comparison test is

    2 dᵢ Gᵢᵢ ≥ Σⱼ≠ᵢ Δⱼ |Gᵢⱼ|, for each i in S.

The experiment compares this test with every actual receiving squared loss
in each fixed Cartesian source domain. A current-input absolute-error or
task-quality decision is a different query.

The source bits b, fine bits p and fixed exponents e are:

| Configuration | b | p | e |
|---|---|---|---|
| H0 | 4,5 | 3,3 | 0,0 |
| H1 | 5,6 | 3,4 | 0,0 |
| H2 | 6,4 | 4,3 | −1,1 |
| H3 | 5,5 | 4,4 | 0,0 |
| H4 | 4,5,4 | 3,3,3 | 0,1,−1 |
| H5 | 5,4,4 | 3,3,3 | 1,0,−1 |
| H6 | 4,5,4 | 3,4,3 | −1,0,1 |
| H7 | 5,5 | 4,3 | 0,0 |
| H8 | 5,5 | 3,4 | 0,0 |

Every tuple qᵢ∈{2,…,pᵢ} is evaluated. The14 full receiver arrays include
zero, identity, signed sums, dense orthogonal and correlated full-rank cases.
Sources and codes are stored in1/128units, coefficients in1/2units,
outputs in1/256units, squared losses in1/65,536units. Complete operands and
outputs are retained in the evidence; no structured matvec shortcut is used.

## Complete finite result

| Item | Recorded count |
|---|---:|
| Configurations / receivers | 9 /14 |
| Source vectors / receiver-source rows | 4,736 /31,744 |
| Computation profiles | 256,000 |
| Candidate source-uniform edges | 464 |
| Safe /unsafe edges | 282 /182 |
| Attaining and reverse-order witnesses | 570 |
| Adjacent joint coarse choices | 20,512 |
| Integer-shift pair cases /all residual combinations | 2,025 /108,241 |
| Rejected semantic damage cases | 8 |

The producer checks residual-interval endpoints using exact Fraction
arithmetic. The independent auditor imports no producer code and enumerates
every admitted integer residual pair for h∈{1,2,3,4,8}, shifts−4…4.
Nonpower h=3 exercises the abstract integer lemma rather than a native format.
The source/profile audit independently uses integer RNE, integer Gram matrices
and direct integer matrix-vector products.

For five-bit sources, let V=[[1,1],[0,1/2]]. Compare baseline precision(3,3)
with(4,3),(3,4),(4,4). Over the entire declared source domain the joint edge
(3,3)→(4,4) and both final local edges are safe; both possible first local
edges are unsafe. Two witnesses have these decoded squared losses:

| Source | (3,3) | First local upgrade | (4,4) |
|---|---:|---:|---:|
| (9/8,11/8) | 1/256 | (4,3):5/256 | 0 |
| (11/8,9/8) | 1/256 | (3,4):4/256 | 0 |

This concerns a guarantee for every source in a declared class. It does not
say that both first steps fail on the same input or rule out an input-aware
controller with additional information.

## Cost and scope

Receiver preparation explicitly pays coefficient reads, hashing and all Gram
products. Certificates pay row tests, scalar products, membership tests and
serialized cache storage. They bind the full receiver identity and source
domain. The corpus records12,544 current source-promise word reads and31,744
cached lookups; its lookup path performs no receiving products. Quantizer
and full validation matvec work are separate. A lookup returns safe edges,
not an optimal action or an absolute quality certificate.

Preparing a dense current Gram or repeatedly testing all dense rows can
match or exceed receiving-GEMM work. Reuse requires a valid static cache;
changed weights, source domains or native-reference queries need new premises.
The logical precision catalog is not an implemented BF16/FP8/INT ISA.
There is no measured neural prevalence, target timing or energy result.

Negative scope records retain an out-of-lattice coarse code, a restricted
fine-representable source population and rejection of a native-reference
query. The tie-parity-removed example is retained and matched to its frozen
literal; its invalid-pair inequality was evaluated manually, not independently
recomputed by this gate. The exhaustive integer-pair audit enforces actual
RNE parity restrictions. No claim is made to enumerate an unbounded coarse
lattice or prove the general theorem by finite testing.

## Provenance and reproduction

- [Complete evidence and manifest](statistics/2026-12-15-heterogeneous-refinement/manifest.json).
- Source `ca5edc437a09c089fddbd92957db3435ff4d593e`;
  annotated tag `research/heterogeneous-refinement-source-20261215`.
- [First hosted run49437014838](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49437014838),
  job152176504864,attempt1; source/protocol frozen before the push.
- Capsule822,958bytes,16members,11,822,386uncompressed bytes;
  SHA256 `4edb8e99484bf2d45ff44b794ec4261a949f900053cf577c48687115ee18d225`.
- Standard hosted CPU, Python3.12.16 standard library; no models, packages,
  caches, uploaded artifacts or paid compute. Per-process CPU180s/wall210s/
  virtual memory512MiB; job10min; raw32MiB/ZIP2MiB. Full capsule precedes
  the compressed-size assertion. No local numerical execution occurred.

Producer CPU5.35s/wall6.65s/peakRSS19,512KiB; auditor CPU1.17s/wall1.22s/
peakRSS108,488KiB. These are different hosted tasks, not target performance
or a speed comparison.

To reproduce with Python3.12.16, run the two scripts on a new output directory,
passing `--protocol-sha256` equal to
`ce364f0a5ba452e478cd4d62d4c7d36e720f9e94aac1401c02d377d991f172e1`.
The producer accepts `--output`; the auditor accepts that directory as its
positional argument. The bounded workflow documents the exact commands.
