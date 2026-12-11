# Actual sign banks reject the strict encoded primary setting

The [admission-ceiling control](2026-12-11-norm-probe-ceiling.md) left a narrow opportunity for a paid finite norm witness. We now sample the actual conditional sign-probe law on those same eight source captures and matched complete W8 matrices. The experiment evaluates fixed candidate outputs, rather than substituting an upper bound on admission for a measured acceptance rate.

[Hosted run 48814035277](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48814035277) passed seven tests and independent regeneration/replay of eight cohorts, 32 candidates, 32,768 banks and 294,912 selected energy values. Source `73b5ff68a3397f430249e43398650e8ccb007117` is pinned by `snapshot/norm-probe-sampling-2026-12-11`.

## Experiment and contract

Each captured cohort has an ordinary nearest-even A8 control and three independent-seeded finite-P256 stochastic candidates, on the same per-row K256 POT grids. Each fixed candidate receives 1,024 separate sign banks. Source and probe generator seeds are distinct and retained. NumPy PCG64 is a diagnostic pseudorandom generator, not a certified native independent-bit implementation.

Nine prespecified nested counts are compared: 1, 8, 16, 24, 32, 42, 63, 96 and 127. Both previous calibrations, three probe risks, 2%/5% relative budgets, both coefficient layouts and all three paired-reference prices are retained. The source radius uses numerical spectral metadata, source bias cap, portfolio and source alpha=0.001. Nearest-even candidates do not inherit that stochastic source certificate; three stochastic draws cannot validate a 0.001 source failure rate either.

For conditional admission intervals, a Hoeffding union bound covers all 3,456 prespecified case/candidate/count/calibration/risk/budget comparisons at confidence 0.99 under the idealized independent-bank sampling interpretation. The half-width is 0.081028. Banks are not independent network inputs. No count or candidate is chosen after seeing its current runtime bank and then granted an unchanged fixed-input guarantee.

Full candidate products and their sign projections are offline evaluation work. The proposed native mechanism still requires an implementable prepared-weight probe in the first low panel; no additional complete runtime GEMM is proposed. All prior complete-output reference norms and nearest-even error controls match. The independent replay uses another source-count formula and reversed projection products with separate prefix reductions.

## Strict encoded primary result

The primary setting uses optimized MGF calibration, source alpha=probe delta=0.001, a 5% relative budget, 42 probes and paired-reference price one. SANA requires three signed-byte coefficient planes per probe, occupying 126 of 128 first-panel slots. ConvNeXt requires two planes, hence 84 slots; at this count its output tail adds a panel.

The previously surviving SANA case05 is block0 at the second captured step. It has the following measured conditional admissions and simultaneous service-cost intervals. Costs are normalized issue demand, not measured hardware time or energy. A cost below one would be favorable.

| Fixed candidate | Admissions out of 1,024 | Admission interval | Cost lower / observed / upper |
|---|---:|---|---|
| Nearest-even control | 0 | 0–0.081028 | 1.019219 / 1.057971 / 1.057971 |
| Finite SR 0 | 0 | 0–0.081028 | 1.019219 / 1.057971 / 1.057971 |
| Finite SR 1 | 0 | 0–0.081028 | 1.019219 / 1.057971 / 1.057971 |
| Finite SR 2 | 1 | 0–0.082004 | 1.018751 / 1.057504 / 1.057971 |

All three stochastic upper admission limits are below the encoded SANA break-even probability 4/33. Every other SANA primary candidate has zero admissions. Thus even the optimistic selective-acquisition lower/observed/upper costs for the six captured SANA cohorts are all one: this primary probe offers no saving over choosing the baseline. Always-probe cost for SR2 is approximately 1.019141 / 1.057893 / 1.057971; the other modes give 1.019219 / 1.057971 / 1.057971.

The two ConvNeXt primary cases also have zero admissions for all four candidates, with cost interval 1.209486 / 1.250000 / 1.250000. Their 84 probe slots cannot be priced as the earlier B24 scenario, which fitted the N192 tail without an extra panel.

Despite rejection, every one of the 32 fixed candidates has actual isolated operator error below 5%; the largest displayed candidate error is approximately 4.055%. In case05 the nearest-even error is 1.064% and the three stochastic errors are approximately 1.495%, 1.470% and 1.500%. This is evidence of conservatism in the combined radius and norm-witness admission mechanism. It is not proof of a network fidelity guarantee or of a sufficiently small unobserved source failure probability.

## What this rules out, and what it leaves open

The strict **42-probe encoded primary setting** fails the paid acceptance test on these fixed candidates, even before observation/preparation/memory/decoding overhead. Nine counts were sampled, rather than all 127 integers; no unproved monotonicity in count is used to extend this conclusion to unsampled counts or other observer families. All other measured counts and contracts remain available in the complete arrays.

The next useful diagnostic separates the source radius from the finite norm witness. Existing saved candidate outputs permit replay of every count without new weights or inference, plus an unpaid geometry-aware control using the small candidate row Gram. Such a control can reveal whether overly general calibration or the numerator radius dominates rejection. Full candidate geometry is an offline oracle, not automatically available runtime metadata. If even that distinction leaves no practical route, change the observation or error contract rather than continue tuning this same scalar bound.

The original eight network fragments remain a limited corpus. Joint source/probe risk, finite arithmetic, bank preparation, actual source retention and final network effects need separate contracts. Neither a low observed operator error nor a favorable offline oracle proves target-chip energy savings.

## Reproduction and retained failures

The successful run preserved a 4,160,200-byte capsule containing every candidate output, all selected bank energies, admissions, intervals, costs and family controls. Only four pinned weight intervals totaling 20,496,384 bytes were read remotely. Producer/auditor peak RSS were 181,892/185,820 KiB and wall times 14.35/12.16 seconds, strictly hosted reproduction resources.

Two setup predecessors are retained transparently. Run48813270031 failed test import before numerics; only the unpublished test import path was corrected. Run48813650341 passed tests and all producer cases but its auditor attempted to recreate an existing transient cache. The correction reuses cached bytes only after requiring receipts identical to the already published full-output payload, with byte-hash checks. No numerical gate was loosened. Both failed sources are tagged and their exact compressed logs retained; they emitted no result capsules.

No local numerical job, new neural inference, model cache or artifact upload was used. [Complete evidence](statistics/2026-12-11-norm-probe-sampling/README.md) includes the exact reconstructible successful log and both failed setup logs.
