# Partial reference energy and legal panel order in SANA

Protocol before replay. Compare early exact finite contributions of 16 or
64 scattered output lanes, ranked by fixed lane position, known gate, known
skip or inaccessible true energy. Retire each contribution from the early
ledger when its complete panel arrives. Separately test whole-panel orders
using the same early features. All physical candidates must report normalized
payload and compare each row with the current exact prefix control and final
offline bound. The exact early lanes are a diagnostic proxy for bit-identical
early evaluation. Any prospective mechanism must price their computation.
Whole-panel orders avoid duplicate arithmetic if legal at the matrix output.
They may change operand reuse and service. Gate-only orders need no skip
values. Skip-based orders assume its data become available early enough.

Forecast. Scattered lanes may cover too little of the reference energy to
match the previously observed one-scalar advantage. Whole-panel movement has
a plausible advantage if known skip energy predicts strong reference panels.
The true-energy ordering and largest-contribution sampling are diagnostic
controls, not deployable policies.

Follow-up predeclared after the arithmetic replay. Carry both native and
gate orders through the same abstract service pipeline. Test natural
versus coordinated skip arrival, two link rates and two vector rates,
and charge zero or four extra observer passes. The range of costs is
a sensitivity analysis, not a reconstruction of actual hardware.

## Results

The control replay matches all 896 native-order decisions and their integer
error sums. All policies apply the same 1/256 at the finite gate-and-add
receiver. The exact final minimum is 1,056,350 B and the exact native
prefix policy uses 1,184,840 B. Lane priorities use fixed positions,
descending gate magnitude, descending skip magnitude, or inaccessible
descending true output contribution. Panel priorities analogously
use the squared gate norm, skip norm, or true output norm per panel.

| Path | Total payload | Rows with less / more than native | Mean initial reference-energy coverage |
|---|---:|---:|---:|
| Native order | 1,184,840 B | 0 / 0 | 0% |
| Order by gate | 1,060,396 B | 620 / 2 | 0% |
| Order by skip | 1,061,336 B | 619 / 4 | 0% |
| Order by true energy | 1,061,462 B | 619 / 8 | 0% |
| 16 fixed lanes | 1,179,234 B | 44 / 0 | 0.21% |
| 16 gate ranked lanes | 1,060,632 B | 629 / 14 | 82.54% |
| 16 skip ranked lanes | 1,061,758 B | 627 / 21 | 85.31% |
| 16 true largest lanes | 1,061,946 B | 626 / 22 | 85.71% |
| 64 fixed lanes | 1,162,540 B | 177 / 0 | 1.01% |
| 64 gate ranked lanes | 1,060,758 B | 628 / 15 | 83.62% |

Gate-based panel order recovers 124,444 of 128,490 B, approximately
96.9% of the difference from the exact final allocation. Sorting by
full energy need not improve greedy allocation on every row.
Sparse reference energies also have substantial potential here, but
scattered lanes need a different matrix schedule. The replay uses
archived exact lane results and does not demonstrate bitwise
recomputation or a cheap prepared projection. The public parent
archive contains source and output rows with gate and skip but full
weights are omitted and need the pinned checkpoint.

## Service sensitivity

An abstract N128 return every four ticks feeds sender observation,
finite checking and packing, followed by carrier transfer and vector
completion. The native and gate-aware policies use the same stages.
The command cost is an extra 0 or 1 start tick. Observer costs use
the same two sender and one checking passes in both routes, with
zero or four extra passes as a sensitivity. Four is not an upper
bound on implementing exact candidate tests. Skip arrival is either
coordinated with matrix return order or kept in native order. End
times are sums across the same 896 rows. Packing peak covers source
and carrier queues. It excludes other state such as the weight bank
and any buffer shared with the skip producer.

| Lanes and link | Skip and extra observation | Raw ticks | Native packed ticks | Gate-packed ticks | Gate-packed peak |
|---|---|---:|---:|---:|---:|
| 64 lanes, 32 B/tick | Native skip order, zero extra passes | 68,096 | 60,323 | 75,040 | 2,304 B |
| 64 lanes, 32 B/tick | Coordinated skip, zero extra passes | 68,096 | 60,323 | 58,418 | 1,792 B |
| 64 lanes, 32 B/tick | Coordinated skip, four extra passes | 68,096 | 101,223 | 101,255 | 2,048 B |
| 128 lanes, 16 B/tick | Coordinated skip, four extra passes and one command tick | 130,816 | 97,445 | 91,052 | 2,048 B |

All displayed profiles use the three-panel skip lag. With coordinated
skip and no extra passes, the 64-lane ordered route improves on the
native packed route in 628 rows and regresses in 45. With uncoordinated
skip it regresses in all rows. At the narrow link with 128 lanes it
improves on the native packed route in 624 and regresses in 26.
A compiler or ISA proposal needs coordinated address-based panel
issue at both producers and an explicit ordering contract for
placing the output. Depending on the vector rate, computing a
certificate can eliminate the benefit even when byte counts fall.
No numerical safety change from permutation is claimed outside
this diagonal receiver and common declared arithmetic.

## Reproduction

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50306710552)
reproduces the independent first arithmetic run, checks every prefix
against non-double-counted credit and the final minimum, verifies the
timing controls and captures both compressed result files.
Use PYTHONPATH=scripts and run replay.py with --output followed by
service.py with --payload pointing to that output. Use .json.gz
suffices for both. The retained archive has all 64 service profiles.
