# Native interval observer certificates

The first hosted run completed successfully. Four scientific contracts are
complete; expanded-alphabet FP32 is **inconclusive at the preregistered cell
cap**. A green workflow does not establish that fifth minimum.

## Contract and method

States are nonnegative native values from positive zero through one, with
retained binary mode. The unfused update is
`RN(RN(s/2) + RN(y/2))`, using nearest-even rounding and gradual underflow.
Mode becomes zero at `s <= 1/8`, one at `s >= 1/2`, and otherwise persists.
Proper initial states have `s < 1/2` in mode zero and `s > 1/8` in mode one.
Current mode and all future modes for the **same supplied input word** are
observed. Every word over the declared alphabet is legal.

The candidate uses classical boundary-preimage refinement and Fraction-based
native rounding. The auditor imports neither candidate nor Fraction reference:
it uses independently implemented integer-dyadic rounding. It checks full
mode-lane coverage, both endpoints of every interval/input, independent quotient
minimality, zero reachability and actual distinguishing words at neighboring
boundaries. Whole-domain coverage additionally relies on the disclosed
monotonicity of the positive native half/add graph and guards.

## Results

| Format / alphabet | Proper minimum | Zero-start minimum | Complete scalar graph | Candidate transition queries |
|---|---:|---:|---|---:|
| Custom p3, bias6 / `{0, 1/4, 1}` | 17 | 14 | 32 states / 96 transitions | 725 |
| Custom p4, bias7 / `{0, 1/4, 1}` | 37 | 31 | 72 states / 216 transitions | 1,966 |
| BF16 p8, bias127 / `{0, 1/4, 1}` | 295 | 243 | 16,512 states / 49,536 transitions | 79,108 |
| FP32 / `{0, 1}` | 27 | 25 | Interval certificate; no scalar enumeration | 3,612 |
| FP32 / `{0, 1/4, 1}` | **Unknown** | **Unknown** | Incomplete construction | 280,867 |

All three finite graphs were independently enumerated and minimized, with a
bijection to interval classes, including their accessible restrictions. The
FP32 binary certificate covers its complete proper domain using interval
coverage and 108 endpoint transitions, rather than sampling interior values.
Independent quotient minimization and native boundary-word replay certify
its exact minima. This extends the earlier binary report's selected FP32
witnesses to a whole-domain upper certificate.

For BF16, the earlier same-contract binary minima were 11 proper / 9 zero-start;
adding only `1/4` gives 295 / 243. These correspond to minimum logical encodings
of nine / eight bits, rather than four / four. Python objects are not physically
packed to those widths. Initialization and actual input acquisition remain paid.

Expanded FP32 stopped at 2048 candidate cells. Its pending boundaries and all
partial cuts are retained. The independent auditor does **not** certify these
partial cells as a minimum, an upper bound or a verified 2048-state lower bound.
No cap was raised, no full FP32 enumeration was attempted, and no retry ran.
The FP32 quarter-extinction family was not reached before this cap; the new
family checks cover only p3, p4 and BF16. General precision laws and the
six-state real-arithmetic comparison remain analytical beyond that scope.

Six unit contracts passed. Seven malformed claims were rejected: missing
coverage, overlapping intervals, a wrong endpoint target, stable over-refinement,
a false neighbor merge, corrupted acquisition, and using the binary FP32
observer for expanded inputs. Full faulty inputs and concrete rejection
messages are retained, alongside all source paths and quotient partitions.

## Provenance and reproduction

- Frozen source: `76cc1b016e35ad4a1c7d3020d9005fe903dcb04f`.
- Immutable tag: `research/filter-interval-observer-source-20261214`.
- Protocol SHA256: `8b55b2ea24cef9fba03bf2649e9aef099fcfd2be624fff1e45effa5b514a3c96`.
- [Hosted run 49277327412](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49277327412), job151610784309, attempt1.
- [Complete evidence](statistics/2026-12-14-filter-interval-observer/evidence.zip): five members, 150,510 compressed / 1,066,724 raw bytes; SHA256 `a5b2fc4d8c49f3e36b9da8bbbdeace3a6f57f39e12d331a06eed1f474ccf3529`.
- [Full hosted log](statistics/2026-12-14-filter-interval-observer/hosted.log.gz) and [manifest](statistics/2026-12-14-filter-interval-observer/manifest.json) retain eight source hashes, resource readings, statuses and member hashes.

The source workflow fixes Python3.12.16 on a standard Ubuntu24.04 hosted CPU,
stdlib only, with no GPU, models, packages, caches or uploaded artifacts.
It caps construction at 2048 cells / 500,000 transition queries per contract
and 1,000,000 queries total. Actual total was 366,278. Candidate and auditor
each have 180 CPU seconds / 210 wall seconds / 512MiB limits. Reproduction
commands and sparse source list are in the frozen workflow.

Observed wall times were 0.66s for tests, 7.97s for construction and 1.46s for
the independent audit; maximum reported RSS was 88,404KiB. These are verification
costs, **not device cycles, energy, simulator acceleration or network quality**.
No local research numerical execution occurred. All full evidence is retained;
the incomplete FP32 result is not replaced by a successful-looking excerpt.
