# Executed packed components with unchanged current decoder words

The optional `packed-components-v1` receiver now executes the standard two-dot
real embedding inside the coherent complex Winograd path. On the existing
24-layer SANA decoder scope, all layer input/output words, final output words
and canonical activation-code/scale rows equal the fixed-minus reference.
Array/ordinary-return vectors fall from 639,216 to 577,696 (9.62%). This closes
the numerical integration gate; it does not establish hardware energy savings.

## Exclusive execution and unchanged quantization

For a selected complex K group, one activation array `[ar,ai]` is retained and
shared by the two dots. Prepared weight banks `[wr,-wi]` and `[wi,wr]` replace
the old three banks; both families are not retained. Original scales, K order,
column order, typed coordinate stores, inverse and bias order stay unchanged.
The two integer results directly supply the real and imaginary components,
without Karatsuba recombination. Every issue pays the normal 128-FP32 return.

Selection uses only prepared shape and support: logical K<=128, a non-real
orbit, and all three original weight forms live in **every** N panel. Larger K
and other support cases retain the original path. This is the established real
embedding described in the [preceding review](2026-12-08-packed-complex-products.md),
not a novel identity or an adaptive precision algorithm.

The source still encodes all three logical forms before packing. It records
their canonical identities, then retains only the packed array and common
scale. Consequently range observations and third-code generation are unchanged;
15,729,280 packing assignments are additional work. The packing-transient counter
counts old three-code plus new packed-code bytes during that copy; it excludes
already charged scales and diagnostic hash/transform workspace. Host validation
scans and diagnostic arrays do not demonstrate a physical encoder schedule.

## Numerical and independent accounting gates

| Scope | Result |
|---|---|
| Twelve distinct saved convolution geometries, first four regions, three state formats | 36 complete word and canonical-row checks pass |
| Affected frozen operators | 3 operators / 30 selected orbit-K groups |
| Complete current 128 px decoder, 24 ordinary 3x3 layers | All 24 layer paths and final output words match |
| Canonical current activation rows | All 24 layer ledgers match |
| Complete dispatch coverage | 591 records per case independently audited |
| Original control versus its historical execution | All calls, work, headers, words and quality statistics match |
| Complete scoped regression | 1,579 tests pass; two existing dependency warnings |

Both full cases independently recompute current activations on their propagated
inputs. The original source-then-weight scaling association is preserved. The
same-code result therefore retains the reference pixel PSNR 49.9438076 dB on this
one reused crop; it is not a new improvement in image quality or a population
benchmark. No new model, capture or output tensor archive is created.

The auditor does not import the receiver, quantizer or packed selector. It
distinguishes the logical three-form grid from physical two-form issues, checks
whole-N admission, one shared 2K source identity, actual weight support, complete
regions, ordinary returns, packing assignments and stored byte inventories.
Corrupted layout, width, sharing, prepared support, third-return, observer or
transient claims reject. Hashes/support alone do not prove numerical values;
the native word and canonical-row gates supply that separate evidence.

## Measured execution counters and their limits

These are actual native execution counters at fixed R16, not the larger cohorts
of the earlier joint-budget projection.

| Counter | Original fixed minus | Packed components |
|---|---:|---:|
| Array and fixed-return vectors |639,216 |577,696 |
| Geometrically valid MAC slots |16,304,766,976 |17,311,727,616 |
| Requested active weight contexts |40,896 |36,976 |
| Useful requested weight-code payload bytes |1,040,121,856 |1,103,364,096 |
| Integer recombination scalar additions |58,521,600 |34,897,920 |

Valid MAC slots include numerical zeros. Requested useful weight payloads are
not measured SRAM reads or backing-cache misses. Larger useful banks and extra
packing can offset fewer padded issues. The earlier projections for R92/R97,
one-slot cache behavior and 2 MiB budgets remain separately labeled projections.
This execution does not turn them into a physical memory or timing result.

The finite old three-return packet service still needs a distinct two-component
owner/update protocol. This gate establishes numerical direct components, not
queue/bank feasibility, prefix-reservation removal or physical energy. CPU
duration is not chip latency. Strong F2/F4 controls remain necessary.

The frozen gate peaks at 2,447,998,976 bytes, full current replay at 1,664,249,856,
and complete scoped tests at 1,129,852,928 (cgroup accounting). All run under 3 GiB,
no swap and CPU quota 2, with no high/max/OOM events; the live Windows-space
guard remains enabled. The [complete capsule](statistics/2026-12-08-packed-components-receiver/README.md)
preserves full reports, both cases' headers and 126 historical source-hash checks.

## Reproduction

Use the already cached, hash-bound inputs identified by the capsule. Run
`probe_packed_components_receiver.py` against its recorded work report for the
bounded frozen gate. Run `probe_cpu_sana_axis_sharing.py` with the recorded
reference/scope, R16, canonical source rows, and cases `coherent46-minus-fp16`
followed by `coherent46-components-fp16`. Then run `audit_coherent46_headers.py`
on the complete current report. Restore raw JSON/header paths from the capsule
when necessary; no checkpoint download is required.

## Supplementary component-range screen

The three-product form restricts both component codes and their signed sum.
After selecting the two-product form, that sum need not be encoded. An
exploratory screen replaces its activation guard with ordinary symmetric INT8
absmax over the two components, sharing one scale. Weight codes/scales and
the native receiver are unchanged. This is a standard quantizer control.

Only the three packing-eligible operators from the same twelve-geometry scan
are executed, using their first four frozen regions and FP16 coordinate state.
The complete source changes, receiver results and work counters are preserved.

| Saved operator | Source SSE change | Output SSE change | Maximum output error |
|---|---:|---:|---|
| Capture 0, `conv_in` | -17.64% | -0.853% | Worsens |
| Capture 0, `up_blocks.0.1.conv1` | -8.67% | -0.00787% | Worsens |
| Capture 1, `conv_in` | -35.49% | -3.074% | Improves |

These are relative changes against each operator's fixed-minus packed control.
The unnormalized sum of output SSE falls only 0.00791%, while source SSE falls
8.67%. The large operator dominates that sum, so it must not replace the
per-operator comparisons or a complete-network quality metric. Both policies
issue the same number of array vectors in every tested operator. Smaller source
SSE therefore supplies neither a traffic saving nor uniformly smaller maximum
output error.

The guard can omit the selected source's signed-sum observation and third-code
construction, while still paying component extrema, scales, rounding and
packing. Counters do not prove a realizable encoder or its energy. The prototype
uses a temporary source-only override and two logical codes, so the existing
three-code header schema is deliberately not exported or advertised as audited.
This remains a weak frozen quality screen, with no new full current forward,
dynamic precision policy or novelty claim. A production variant would need an
explicit new grid/schema and a separate complete-network gate. Full provenance
and the original prototype are in the [supplementary capsule](statistics/2026-12-08-packed-component-range-screen/README.md).
