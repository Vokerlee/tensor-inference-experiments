# Endpoint recoding helps LTX FFN sources, with substantial additional work

A fixed endpoint-recoding rule improves pooled LTX last-FFN source SSE33.88%
against the existing shared half-step policy on all reused source captures.
Its source HIGH entries more than double. SANA and attention gains are much
smaller. This is a quality/work tradeoff worth a bounded receiving check for
FFN, not a universal improvement or an energy result.

## Fixed mechanism and controls

Reuse all336 entries and364 groups from the
[shared-affine portability study](2026-12-07-shared-affine-portability.md):
48 SANA decoder operators and288 LTX attention/FFN calls. Source values,
transformed positive zeros and original shared-policy codes/steps/centers
reproduce. No network, input, threshold or calibration data is added.

Keep the original affine8 normalization and its half-step integer query `q`.
Previously admitted balanced fine rows remain unchanged. For a previously
rejected row, include zero in its integer endpoints `lo=min(0,min q)` and
`hi=max(0,max q)`. When `hi-lo<=511`, try these exact representations:

- Lower endpoint: `center=lo+128`, `HIGH=floor((q-lo)/256)`.
- Upper endpoint: `center=hi-127`, `HIGH=floor((q-hi+255)/256)`.
- In either case `LOW=q-center-256*HIGH` is signed INT8 and
  `q=LOW+256*HIGH+center` exactly.

Lower HIGH is0/1 and upper HIGH is-1/0. Admit a format only when its HIGH
degree is at most4; smaller degree wins, lower endpoint wins ties. If neither
qualifies, keep the exact original coarse fallback. The selected fine values
and half-step remain unchanged: the experiment changes their representation
and admission, not their quantization grid. Old balanced fine rows may still
have HIGH magnitude2.

Generic shifted slicing, frequent nonzero slices and compensation already
exist, including in [Panacea](https://arxiv.org/abs/2412.10059). They are not
claimed as new. This is a current-source admission experiment with explicit
work and a different fixed-array receiver contract to be tested.

## Complete source-only results

SSE is pooled only within each source role; HIGH/offset counts are unique
source opportunities before output-panel fanout.

| Source role | Old shared SSE | Endpoint SSE | Change | Old/new HIGH entries | Old/new offset rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| SANA post-F2 | 3,587,236.0645 | 3,563,161.0003 | -0.67% | 22,371 / 27,887 | 57,827 / 57,827 |
| LTX attention output | 125.044587 | 124.845993 | -0.16% | 327 / 356 | 8,829 / 8,829 |
| LTX last FFN | 25.418416 | 16.806011 | -33.88% | 26,491 / 55,922 | 27,119 / 27,121 |

New endpoint admission refines1,661/8/9,965 additional rows respectively.
FFN selects the lower endpoint9,963 times and the upper endpoint twice.
Its new source SSE also improves46.82% over the previous two-DIV hybrid's
31.603931, but its offset demand is much larger than that hybrid's13,397 rows.
Source error alone cannot determine receiving-output error or choose hardware
policy. In particular, keep the strong uniform affine9 receiving baseline
from the [actual-weight study](2026-12-07-bounded-ltx-refinement.md).

## Pay the endpoint and carrier services

In this version, obtain integer endpoints during initial carrier production
for **all** rows. Whether a row is deferred is known only at the end of that
pass; charging endpoint reductions solely to deferred rows would require an
extra pass or an undeclared predictor. Then reread the retained carrier for
deferred rows to count both endpoint tails before the normal emission pass.

| Source role | Endpoint integer comparisons | Tail comparisons | Extra proposed carrier reads |
| --- | ---: | ---: | ---: |
| SANA post-F2 | 35,627,008 | 26,392,448 | 19,794,336B |
| LTX attention output | 4,700,160 | 4,651,520 | 3,488,640B |
| LTX last FFN | 18,800,640 | 13,888,000 | 10,416,000B |

Carrier-read accounting assumes packed12-bit retained carriers; dense NumPy
arrays are reference storage, not proof of that packing. No cycles or energy
are assigned. SANA and attention's small error changes do not currently
justify this extra mechanism. FFN's larger quality change merits a receiving
comparison, while its doubled HIGH entries and extra read must remain paid.

Endpoint fine rows can require HIGH **and** a nonzero center together. The
receiving product must merge LOW, sparse256*HIGH and center*SUMW in integers
before its FP32 scale. The old exclusive-offset/HIGH receiver is unsuitable.
No second dense HIGH pass is admitted by this source rule, but that does not
remove sparse weight-row gathers or partial-sum service.

## Verification and next gate

Direct scalar equations independently reconstruct every selected query,
format, LOW/HIGH word, center and step across29,687,808 original source values.
Seven focused tests include positive/negative tails, zeros, preserved prior
admission, exact rebuilt integer products and five rejected LOW/HIGH/center/
step/format corruptions. The bounded run uses VmHWM81,756KiB under a200MiB
cap, no swap, one CPU and zero OOM events. No Torch or downloads are used.
All scalar/row statistics and hashes are preserved in the
[immutable capsule](statistics/2026-12-07-endpoint-refinement/README.md).

Before treating extra reads as unavoidable, test an alternative: derive
integer endpoints from the already observed floating-point min/max and shared
normalization header **before** the source-query stream. Existing lower-end
normalization may be reused; the upper endpoint needs additional header work.
This could count the three candidate HIGH degrees in one source pass, at the
cost of header queries and parallel counters. It is not implemented here.
Require identical selected codes, steps, centers and modes on every preserved
source, then price the header service. Follow with the same twelve real
receiving projections and strong baselines; no full-network claim follows
from this source screen.
