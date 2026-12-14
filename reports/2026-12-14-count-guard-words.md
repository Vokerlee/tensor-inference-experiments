# Count encoders and native finite-word certificates

The first hosted run completed all declared finite contracts. Independent
integer rounding confirms that the same count statistic can admit different
mode histories under different controller precision or normalization graphs.
This is a numerical-language result, not an energy or network measurement.

## Numerical contract

Controller precision `p` uses unfused `RN(RN(s/2) + RN(y/2))`, nearest-even
rounding and gradual underflow. Lower threshold is `1/8`, upper `1/2`;
both guards are inclusive. Start is statistic zero / mode zero. Statistics
are encoded in BF16: either correctly rounded `k/n`, or the separately declared
`min(1, RN8(k * RN8(1/n)))`. Count inputs are integers before normalization.
Every letter in the declared count alphabet is admitted at every logical tick.

The queried word is `110110`: two shortest completed high runs separated by
one low step. A complete backward certificate retains every source/target
preimage and interval layer. The independent auditor checks all endpoints,
neighboring outside words, target guard clips and unions. Native monotonicity
then covers the intervening scalar words without FP32 scalar enumeration.

## Verified finite results

| Source encoder / valid count | Controller | Word `110110` from zero |
|---|---|---|
| Direct division / 9 | BF16 | Impossible |
| Direct division / 25 | BF16 | Possible |
| Direct division / 9 | FP32 | Impossible |
| Direct division / 25 | FP32 | Impossible |
| Rounded reciprocal / 25 | BF16 | Impossible |

The positive and negative verdicts cover **all source-letter choices**, not
just one chosen forward sequence. The direct BF16 source for `22/25` is
`225/256`. From statistic `1/8`, its next exact sum is `257/512`: BF16 rounds
this midpoint to `1/2`, whereas FP32 retains it. Two following zero sources
therefore exit high in BF16 and remain high in FP32. Rounded-reciprocal
normalization instead emits `226/256` for count22, so that same BF16 controller
also loses the queried word. Adjacent count letters and complete preimages
establish impossibility in the negative cases.

Coverage also includes:

- All 33,152 count letters for `n=1..256`, checked against both controller
  precisions and exact integer preimage formulas: 66,304 native comparisons.
- 133 complete word certificates: five device-format cases plus all64 six-bit
  words for each of two small formats. Independent complete native graphs have
  32 and 72 proper states and agree with every small-word verdict.
- Twelve canonical-generator cases: controllerp8/p24 and lower powersh3..8,
  with all native edge realizations and independently minimized word recognizers.
  These finite checks do not execute the general infinite-language proof.
- Complete direct/reciprocal source maps for counts25,128,256. Both encoders
  agree on full128/256 power-of-two groups. Separate scalar tie fixtures use
  denominator512; they test rounding boundaries, not a 512-lane hardware claim.
- Six unit contracts; seven malformed numerical/source claims and one scope
  mislabel were rejected, retaining full faulty records and concrete reasons.

## History and resource-query scope

The forbidden factor needs its leading zero: `0110110`. Starting instead from
the proper high state `7/16`, sources `0,0,228/256,0,0` produce current-plus-future
`110110` in both precisions. An unanchored ban or an invented zero reset is wrong.

A standard dwell graph admits zero Hamming distance to `110110`. Intersecting
it with the anchored forbidden-factor constraint gives minimum1; complete
enumeration of its64 candidate words checks both path bounds. Actual source
paths attain `110111` in the relevant negative cases. Hamming distance is a
**diagnostic**, not energy. If an actual paid reference prefix `11011` is known
for the FP32/count25 direct case, the sixth mode must be high. A legal
`M=1,N=128,K=256` ideal work query consequently selects two BF16 row/panel issues
rather than allowing one FP8 issue. Prefix acquisition, format admissibility,
memory traffic and physical timing remain separate obligations.

The input alphabet describes an uncertainty class; a trained network may admit
fewer correlated histories. Variable group sizes, padding, a changed source
encoding or updates once per native issue require the corresponding contract.
No optimized simulator saving, target energy, task accuracy, current ISA support
or complete expanded-FP32 observer minimum follows from these results.

## Provenance and reproduction

- Frozen source: `57b6ac235e89c0daba95b1b847fcdb6ddca5f735`.
- Immutable tag: `research/count-guard-words-source-20261214`.
- Protocol SHA256: `29a3825c154f6d6d6bb5d2267891372bb432841a5cc9ef8a085758f18e468069`.
- [Hosted run49285982164](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49285982164), job151640647118, attempt1.
- [Complete six-member evidence](statistics/2026-12-14-count-guard-words/evidence.zip): 229,173 compressed / 1,490,633 raw bytes; SHA256 `f18ff175e0b04d3daae1e5a256a6b6929647079046997c326ecff4493918b139`.
- [Full log](statistics/2026-12-14-count-guard-words/hosted.log.gz) and [manifest](statistics/2026-12-14-count-guard-words/manifest.json) retain source hashes, resource readings, count maps, all certificates and oracle checks.

Reproduce with the commands and sparse source list in the frozen workflow.
Python3.12.16/Ubuntu24.04 standard hosted CPU, stdlib only; no GPU, models,
packages, caches or uploaded artifacts. Actual candidate native transition
queries:113,854; count-encoder rounding requests are counted separately.
No cap was reached. The producer took2.31s wall and the independent audit0.62s;
maximum reported RSS55,632KiB. These are verification costs, not device cycles
or an inference/simulator speedup. No local research numerical execution ran.
