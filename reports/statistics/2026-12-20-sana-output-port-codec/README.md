# Port-side SANA feedback conversion versus exact backing

The [early output workspace comparison](../2026-12-20-sana-output-feedback-lease/README.md)
found an ideal local half-width schedule at a 192 KiB cap. Paying for
conversion on the shared vector path missed the protected output deadlines.
This replay prices a local converter and gives the exact schedule another
option at the same cap: keep five FP32 panels locally and send four to
backing. The matrix context, attention computation, raw skip, BF16
operands and ascending K128 traversal are inherited.

## Charged routes

- The port-side converter has a 512 B FP32 input staging slot and a
  512 B reload/output staging slot. It charges one conversion tick per
  N128 row on each write and reload. The same result port is held for
  conversion and the half-width transfer, totaling two ticks per row at
  256 B/tick. This accounts for a proposed converter beside the port.
  It grants no parallel use of that port or use of the shared vector
  unit for the conversion. The final FP32 return and BF16 output staging
  are unchanged. Recheck the raw service order with those costs. As a
  robustness control add one serial setup tick per partial save or reload
  while holding all port orders fixed.
- The exact route sends four fixed panel states through a streaming
  512 B staging slot. Every spilled store and reload locks the result
  endpoint and DMA together, with duration set by the slower endpoint.
  It reserves separate backing records for the four panels. The matrix
  computation and last-read reuse remain exact. Compare spilling panels
  5–8, panels 2–5, and panels 1, 3, 5 and 7 (zero-based). The five
  local FP32 states occupy 160 KiB before the BF16 output staging and the
  512 B link scratch. The return reuses panel zero's address after its
  final reload. This assumes a streaming transfer between the two
  endpoints. A whole-record staging requirement or a DMA setup cost
  would change the comparison.

These are two different hardware provisions. Neither route is granted
an extra shared port. The codec requires a dedicated conversion path,
and exact spill requires bandwidth and backing capacity. The results
price cycles, port service, scratch and backing bytes, without area
or energy estimates. The test inherits the 192 KiB cap on *early
projection workspace* within the larger result SRAM. It checks the
same five published output deadlines and retains the exact fenced and
early subset controls.

## Results

At 256 B/tick DMA, the port-side conversion and the alternating exact
spill both preserve raw export at 495,324, first QKV at 1,047,069,
first complete attention at 1,547,697, first projected output at
1,555,361, and final projected output at 1,895,009 modeled ticks.

| Wide-DMA route | Early workspace | Feedback traffic on DMA | Final output |
| --- | ---: | ---: | ---: |
| Local exact reuse | 304 KiB | 0 B | 1,895,009 |
| Port-side conversion | 177 KiB | 0 B | 1,895,009 |
| Port-side conversion with setup | 177 KiB | 0 B | 1,895,049 |
| Exact alternating spill | 176.5 KiB | 2,097,152 B | 1,895,009 |
| Exact spill of last four panels | 176.5 KiB | 2,097,152 B | 1,895,521 |
| Exact spill of middle four panels | 176.5 KiB | 2,097,152 B | 1,896,033 |

The setup control delays first complete attention and first projection
by 40 ticks each. The two contiguous exact placements miss these
deadlines as well. The alternating control ties all five deadlines
with the same extra DMA bytes. Placement relative to the other port
users therefore matters even when the amount of overflow is fixed.
Without the extra setup, both routes use the same result-port service at
wide DMA after charging the local converter. The codec's main verified
resource advantage in this profile is avoiding **2 MiB of feedback
traffic on the shared DMA**. It does not improve the tested cycle or
workspace result over the alternating exact spill.

With DMA at 32 B/tick, the previous exact fenced route with reclaimed
QKV inputs remains at 4,083,199 ticks and meets all its deadlines.
A narrower feedback record in the early route does not displace it.

The result confines the original apparent capacity advantage to
comparisons without the exact backing choice. A case for the local
converter now needs a concrete limit on available DMA service or
backing traffic in this window. It also needs numerical validation
after this output projection and exact skip. Earlier SANA FC2 data
remain a separate numerical cut. This replay reports neither measured
hardware timing nor end-to-end numerical quality.

## Reproduction

```sh
python3 scripts/check_sana_output_feedback_lease.py --port-side --ports narrow --output /tmp/narrow.json
python3 scripts/check_sana_output_feedback_lease.py --port-side --ports wide --output /tmp/wide.json
```

[Hosted run 50676594228](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50676594228)
at [snapshot/sana-output-port-codec-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-output-port-codec-20261220)
produced the [narrow](narrow.json.gz) and [wide](wide.json.gz) calendars.
