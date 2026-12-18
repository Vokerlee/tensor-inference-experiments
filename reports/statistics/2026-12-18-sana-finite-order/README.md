# Finite bounds under coordinated SANA panel order

Before execution. Compare the native and gate-prioritized panel issue under
the same two-round BF16 reference and strict tolerance 1/256. Charge each
candidate using either a symmetric codebook residual radius or the actual
input reconstruction residual. Both add the implied rounding envelopes
without executing either candidate BF16 rounding. Actual candidate outputs
are replayed separately to validate the bound and measure error. Use the same
decoded candidates and exact prefix reference credit. As controls include the
earlier interval proof and exact candidate ranking. Compare against exact
fixed BF16 and report model ticks for vector and transfer profiles.

Prediction. The actual residual bound should recover more of the exact-order
benefit than a single codebook radius. At 1/256 many candidates may be near
the BF16 rounding scale. If paying for the new observation erases latency
gain, retain the ordering result as a storage claim with stated conditions.

Follow-up after the first successful result. Add the existing code-cell
interval certificate under the same permutation and price the same declared
producer and skip schedules. Compare observer passes at equal throughput
with raw BF16 and native packed paths. Model ticks exclude matrix reissue,
weight reloads and other address-side overhead.

## Finite arithmetic and payload

For each candidate, enclose its unrounded product by a center and radius.
Add the rounding allowance for that magnitude, then add a second allowance
at the resulting bound on the magnitude of the sum with the BF16 skip.
Use the finite reference output lane to compute the central distance.
The residual path uses the candidate's actual unrounded product as center.
The radius path uses the reference unrounded product as center and the
largest codebook rounding gap times the gate as an envelope. Both rely on
the actual finite reference for prefix credit and need the skip by choice
time. Candidate rounds are only executed by the separate control.
The interval path reuses the already published joint relative-error bound.

| Proof | Native bytes at 1/128 | Gate bytes at 1/128 | Native bytes at 1/256 | Gate bytes at 1/256 |
|---|---:|---:|---:|---:|
| Fixed exact BF16 | 2,064,384 | 2,064,384 | 2,064,384 | 2,064,384 |
| Exact candidate control | 984,428 | 972,862 | 1,184,840 | 1,060,396 |
| Joint interval | 1,147,160 | 1,047,770 | 1,410,444 | 1,236,816 |
| Candidate residual allowance | 1,088,310 | 1,017,234 | 1,486,638 | 1,266,884 |
| Codebook radius allowance | 1,262,146 | 1,108,484 | 1,585,836 | 1,408,554 |

At 1/256 the residual allowance saves 219,754 B with gate order
relative to that same allowance in native order. It improves 722
of 896 rows and regresses in 20. Both envelopes certify every
chosen row under their declared prefix credit. After reordering,
the interval bound is smaller in aggregate bytes than the residual
allowance at 1/256 but larger at 1/128. Neither can be ranked
by payload alone without the schedule and observer implementation.

## Service sensitivity

An extra command tick is charged to the gate-order path. The declared
model uses a three-panel skip lag. The observer pass cost is swept
independently of the certificate mathematics; a given number of passes
has not been calibrated to these certificates on hardware.
Times are sums for 896 rows.

| Lanes and link | Proof | Extra passes | Coordinated skip | Raw ticks | Native packed | Gate packed |
|---|---|---:|---|---:|---:|---:|
| 64 and 32 B/tick | Residual | 0 | Yes | 68,096 | 66,845 | 62,029 |
| 64 and 32 B/tick | Residual | 2 | Yes | 68,096 | 71,217 | 70,847 |
| 64 and 32 B/tick | Residual | 0 | No | 68,096 | 66,845 | 77,906 |
| 128 and 16 B/tick | Residual | 4 | Yes | 130,816 | 113,908 | 101,907 |
| 128 and 16 B/tick | Radius | 4 | Yes | 130,816 | 119,462 | 109,661 |
| 128 and 16 B/tick | Interval | 4 | Yes | 130,816 | 109,777 | 100,787 |

At 128 lanes and 16 B/tick the residual route at four extra passes
improves on raw in 854 of 896 rows. Its packing-queue peak is 2,048 B
versus 1,792 B raw. At 64 lanes and 32 B/tick, two extra passes erase
the aggregate latency benefit over raw. The proposed order is relevant
when both consumers use the same logical lane positions and skip can
keep pace. The modeled times are conditional and count neither
weight reloads nor changes to matrix service. The capture records skip
before the projection and gate at block entry, which establish data
dependencies but do not give device bank readiness.

## Verification

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50307498907)
checks endpoint cases, compares every actual candidate error with
both envelopes, and matches the archived exact gate and native
decisions at 1/256. It verifies all prefix contracts and records the
whole cost sensitivity. Reproduce from the experiment checkout using
PYTHONPATH=scripts and this directory's replay.py with --output
ending in .json.gz. The archive payload contains the integrated result.
The first successful run contained the two envelopes before the
interval control and service comparison were added.
