# Nearest-tie choices add little operand reuse on contiguous LTX inputs

Choosing the preceding code at an exact nearest-rounding tie reduces modeled
nonzero operand changes by **0.73%** for the eight-bit control. Even an exact
selector with knowledge of future ties reaches only **1.14%** on the same
sixteen-row cohorts. This narrow rule does not justify a full-model campaign.
It remains a measured component, not a hardware-energy or novelty result.

## Numerical and data contract

Reuse twelve old LTX-Video 0.9.7-dev inputs: blocks 0/23/47, steps 0/49,
attention-output and final FFN projections. Each has 128 native consecutive
tokens in each of two separately reset CFG branches. Features are K4096 or
K16384. Archive hashes, BF16 word identities and original anchor-match records
pass; no model, weights, new capture or tensor-output archive is used.

Divide features into K256 groups and tokens into sixteen-row cohorts.
For each current row use the smallest containing power-of-two scale in the
declared symmetric integer range. These grids differ from the continuous-amax
RNE127 grid used in [earlier compression measurements](2026-12-08-ltx-code-deltas.md).
The controls here compare the same POT grid at each width.

Let `z = x / alpha` be the normalized source and `q = RNE(z)` its code.
If the preceding retained nonzero code is another nearest integer, select it.
Otherwise retain `q`. RNE zeros remain zero. Every element has exactly the same
squared source error as its RNE control, including when row scales change.
The error direction and bias can change; receiving-output, trajectory and task
quality do not follow from this source property.

## A baseline that retains inputs through zeros

Zero bypass need not write zero into multiplier input registers. A technical
[disclosure](https://patents.google.com/patent/WO2024248882A1/en), paragraphs
0079–0085 and Figures 6–9, describes holding inputs while supplying a separate
zero to accumulation, including delayed pipeline control. This is disclosed
prior art, not a physical measurement reproduced here.

The initial screen compares adjacent rows. The final, stronger control compares
against the **last nonzero operand**, preserving that state across zeros. Both
versions remain in the evidence. A hold counts only for a nonzero current code
equal to that retained code. The first nonzero value after reset requires an
update. No new zeros are introduced.

An independent offline control minimizes updates per scalar lane over all
nearest choices in a cohort. It uses two dynamic-programming states and knows
future values. Its optimum bounds improvement for this exact choice set and
reset policy; it is not a deployable live selector or a bound on other methods.

| Width | RNE updates after zero/hold controls | Live tie rule | Offline optimum | Live reduction | Maximum reduction |
|---|---:|---:|---:|---:|---:|
| 4 | 3,182,307 | 3,168,527 | 3,165,464 | 0.43% | 0.53% |
| 6 | 11,495,082 | 11,431,991 | 11,408,602 | 0.55% | 0.75% |
| 8 | 18,504,146 | 18,368,465 | 18,293,768 | **0.73%** | **1.14%** |

Each width visits 31,457,280 values in 7,680 cohorts. In the eight-bit case,
7,444,920 values are already zero and 5,508,214 nonzero holds belong to the
baseline. The live rule gains 161,122 holds but loses 25,441, for a net 135,681.
Only 134,138 codes change; all per-operator and per-cohort records are retained.
These twelve calls of one short clip are not independent videos or a complete
transformer energy profile.

## Conditional hardware meaning

Identical codes give identical raw integer products only with unchanged
weights and the specified arithmetic. Applying the current row scale outside
the raw product permits changing scales. This is a proposed integer contract,
not an existing FP8 mode or an analog exactness assumption.

The table counts possible multiplier-input changes under a retained-operand
model, not executed or removed matrix calls. Ordinary row products, required
accumulations, partial-sum movement and 128 FP32 outputs remain. A product
register overwritten by zero bypass is not automatically a nonzero-product
cache. Actual pipeline storage and enables determine what can be held safely.

Without gateable internal state, clock savings may be zero. Stable inputs
already suppress combinational data transitions; do not credit that again.
Even with gating, the opportunity applies to a component of array energy.
Uniform energy per counted event is only a comparison model, not an extracted
circuit model or a physical whole-chip bound.

The live rule needs tie information, retained codes and selection. Its sample
contains 29,491,200 potential comparisons shared across output panels. One
K256 eight-bit code state costs 256 bytes per active source context. Central
hold flags would require up to 256 additional bits per issued vector unless
the implementation derives them locally; local detectors have their own cost.
Weight-version resets, skewed control, interleaved contexts and output-state
correctness remain explicit obligations. Fixed 256-byte array input and
128-FP32 output interfaces do not shrink from these counts.

## Validation and decision

The independent audit exhaustively checks 4,096 length-four sequences over
eight declared values against brute-force choice enumeration. A separate
framework agrees on 195,840 finite-BF16 grid values. All 46,080 saved cohort
records are recounted; real-source squared errors and zero masks agree
elementwise. These checks cover arithmetic and the stated oracle, not gates,
receiving error or model quality.

All three numerical jobs complete under the memory/swap guard; their maximum
recorded peak is 693,313,536 bytes, with no high/max/OOM events. Complete
payloads, prototypes, hashes, checks and resource records are in the
[statistics capsule](statistics/2026-12-08-ltx-tie-holds/README.md).

Keep the nearest-only variant as a weak result. A wider deadband may trade
source error for more holds; that is a different numerical policy requiring
its own curve, strong baseline and receiving/quality checks. Generic operand
reuse, gating or stateful quantization is not a new inference principle.
