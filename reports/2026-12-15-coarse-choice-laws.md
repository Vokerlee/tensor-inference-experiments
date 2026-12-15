# Permitted coarse outputs change exact receiving-error guarantees

The first independently audited hosted check supports the proposed complete
rank-one classes on every declared finite source domain in the frozen corpus.
It also confirms that changing zero values is a substantive action change:
equal coefficient magnitudes can give different guarantees when signs differ.
This is a numerical verification of specified receivers, not a proof over all
real receivers or a demonstrated accelerator optimization.

## Reproducible result

- [First run 49580391819](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49580391819),
  job `152669863638`, attempt 1: success.
- Executed source: `790cdc8eb5b31c5858f50517be62f014db483d49`;
  retained tag `snapshot/coarse-choice-laws-20261215`.
- Complete [index](statistics/2026-12-15-coarse-choice-laws/index.json),
  [six-member evidence archive](statistics/2026-12-15-coarse-choice-laws/evidence.zip)
  and [original job log](statistics/2026-12-15-coarse-choice-laws/hosted.log).
- 964 cases, including 954 supported structural predictions and 10 deliberately
  unsupported actual-maximum cases; 39,860 complete source-minimum records.
- Zero prediction mismatches; 536 safe and 428 unsafe cases. This split is a
  designed verification corpus, not a benefit or prevalence rate.
- Eight actual evidence corruptions rejected, including a legal but suboptimal
  clipped witness for the unbounded oracle.

The corpus is fixed in the executed core source: all signed small rows of
length 1–3, separated-weight chains up to length 5, exact boundary neighbors,
permutations/zero columns and actual-maximum controls. No model or package
download, GPU, cache, artifact service or simulator was used. Complete minima
are preserved for every source; the archive does not list every individual
finite coarse action separately.

## Four different comparison contracts

Independent sources take values in `{0, 1, 2}`. The fine nearest book is
`{0, 1.5, 3}`; header 3 is a bound, not an actual maximum. The reference is
the exact real receiving dot product. Universal order means fine error is
no larger than the error of **every** permitted coarse choice.

| Coarse action set | Proposed rank-one universal class |
|---|---|
| Fixed nearest on `{0, 3}` | Every receiver |
| Adjacent floor/ceil multiples of 3 | Initial singleton/equal pair; later magnitude at least five times the preceding absolute sum |
| Either finite code `0` or `3`, even at zero inputs | Initial singleton/equal pair; later magnitude at least `5(P + N) + max(P, N)` |
| Any integer multiple of 3 | Zero, one active coefficient, or exactly two equal absolute coefficients |

For the finite full rule, `P` and `N` sum preceding magnitudes with signs
agreeing/opposing the new largest coefficient. They are defined again at
each index. All displayed threshold equalities are included. General proofs
are separate from this finite receiver corpus.

The unrestricted integer oracle is exact: the receiver's image of integer
vectors is its coefficient GCD times the integers. An extended-GCD witness
attains the nearest multiple. The independent auditor instead checks modular
residue distance. Neither silently clips the integer code range.

## Distinguishing records

The archive stores doubled signed errors `F`, `C`. Its contrast is `C² − F²`,
four times the physical squared-error difference; a negative minimum disproves
universal order.

| Context and receiver | Action set | Exact oracle result | Recorded minimum contrast |
|---|---|---|---:|
| Bound, `(1, −1, 11)` | Finite full | Safe for every source | 0 |
| Bound, `(1, 1, 11)` | Finite full | Unsafe | −21 |
| Bound, `(1, 1, 11)` | Adjacent | Safe for every source | 0 |
| Bound, `(40, 8)` | Adjacent | Safe at ratio 5 | 0 |
| Bound, `(40, 8)` | Finite full | Unsafe at ratio 5 | −576 |
| Bound, `(48, 8)` | Finite full | Safe at ratio 6 | 0 |
| Bound, `(48, 8)` | Unbounded | Unsafe | −2880 |
| Actual maximum 3, `(3, 1)` | Adjacent | Safe | 0 |
| Actual maximum 3, `(3, 1)` | Finite full | Unsafe; no structural prediction asserted | −9 |

For the sign-sensitive failure, case 646 has source `(0, 0, 1)` and coarse
tuple `(3, 3, 0)`, with `F = 11`, `C = −10`. The permitted optimizer changes
two zero sources. Ordinary nearest rounding and adjacent rounding forbid
that action; this is not a failure claim about those policies.

An actual maximum supplies a zero-error anchor only if actions fix exact
codepoints. Case 954 instead permits changing maximum 3 to coarse 0: at
source `(2, 3)`, coarse `(3, 0)` gives `F = −3`, `C = 0`. Deleting the
maximum would remove a legal cancelling action. Conversely, `(1, 1, 1)`
fails the bound/adjacent test but passes its actual-maximum version.

## Verification and limits

The independent auditor imports no candidate numerical module. Finite cases
use Cartesian scalar `(source, code)` pairs and direct receiving products;
unbounded cases use modular image-lattice distance. It checks full corpus,
source order, choice counts, attaining witnesses, source hashes and every
minimum, rather than only testing the proposed inequalities a second time.
The preimplementation protocol digest is bound into the workflow and capsule.

Host producer/audit/corruption times were 1.41/1.06/2.51 seconds, with peak
resident memory 20,828/38,724/63,304 KiB. These are verifier-host costs only.
No device cycles, energy, task quality, general FP32 accumulation correctness,
BF16 support bound or multi-output modular theorem was measured here.
Some long integer coefficient chains are mathematical receivers, not native
BF16 weight fixtures.

The result identifies which information an exact analysis can lose by
discarding coefficient signs or enlarging its action set. It does not
establish that universal oracle dominance is a useful runtime requirement.
Budgeted adaptive precision can remain useful when this stronger property
fails. No further model/constant sweep is implied by a successful check.
