# Coalescing certified SiLU panels at a 256-byte boundary

The [isolated packet comparison](../2026-12-20-ltx-silu-order-format/README.md)
lost its narrow packet advantage when each N128 record was
rounded to a 256-byte transaction. This replay allows consecutive
encoded records to share lines while keeping the receiver's
absolute 1/32 output RMS bound and the same three affine
fixtures. The numerical source is 320 archived BF16 LTX rows.
The [inverse service replay](../2026-12-18-ltx-streamed-inverse-service/README.md)
has modeled producer events for encoded FP32 return records.
Those event times are not native timing for these BF16 rows.
Use the same explicit eight- and 32-tick ingress profiles as
the first comparison.

## Line and lifetime contract

A source panel occupies a 256-byte reservation on arrival.
For a converted panel, observe, encode and append its record to
the separate compact stream. At the append, reserve every
occupied 256-byte line, including an unfinished line. Last
reader release of the original BF16 staging follows completion
of the append and any complete line writes. An unconverted
wide record can stay in its original slot throughout, with the
same modeled write and read as the prior control. Packed
records may cross transaction boundaries while sharing one
stream. A two-byte format directory is appended before the
late reader. Assume the completed stream extent is carried by
the existing control state. Charge every complete-line write,
the final flush, one staging tick per encoded record, a read
of every occupied line, and decoding. The final BF16 panel and
the common RMSNorm and SiLU service are included.

The in-place assembler treats the open line as part of the
owned destination. The separate-assembler variant additionally
reserves a 256-byte working slot from first append until final
flush. Each variant counts temporary coexistence with the
original raw input against the same row arena. Neither can
release a compressed line before the RMS dependency permits
consumption. This is a declared local placement and service
model. It assumes addressable sub-line appends in the in-place
variant and does not infer a native cache policy.

Compare fixed wide, isolated exact and certified narrow layouts,
coalesced exact exponent packets, and coalesced certified narrow
packets with four or eight paid observation passes. The exact
compactor receives the same free exponent metadata as in the
predecessor. Rank safe choices by lateness when the future
raw suffix fits and by physical bytes with payload headroom
otherwise. The exhaustive held-row control may choose any
safe current packet and uses the same service and transient
cost. Spectrum stresses and numeric receiver evaluations reuse
the exact same three controlled affine fixtures.

## Results

At the 32-tick arrival gap, in-place merging restores a useful
capacity regime. Counts below are completed rows out of 320 with
the common numerical certificate.

| Arena | Wide | Coalesced exact | Coalesced narrow, in place | Narrow, separate assembler | Narrow, eight observer passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 B | 0 | 0 | 320 | 8 | 149 |
| 1,792 B | 0 | 320 | 320 | 8 | 320 |
| 2,048 B | 320 | 320 | 320 | 320 | 320 |

The minimum settled exact packet footprint after coalescing is
1,792 B on every row, before transient storage. At 1,536 B,
allocating an additional line for assembly instead of appending
in place removes most of the causal selector's coverage.
At 1,792 B the in-place narrow route saves 0–16 ticks against
coalesced exact, with a paired median of 8 ticks and six ties.
Charging eight observer passes raises the median to 373 ticks
against 349 for the coalesced exact control. At 2,048 B the
selectors with the lower observation price use the wide route
at 328 ticks; the compact option does not improve the modeled time.
The 1,536 B setting gives a placement/capacity opportunity,
whereas the wider settings test whether a feasible exact
schedule can already win.

At eight ticks between arrivals and a 1,536 B arena, neither
the coalesced narrow selector nor the exact-search sample
finds a row that fits. This is also a physical exclusion:
the fastest conversion costs at least 25 ticks, including
four observer passes, two encode passes and an append.
When the eighth panel arrives, at most two originals
have been converted. If both converted records fit in one
line, they save only 256 B against the eight raw
reservations. The resulting 1,792 B lower bound precedes any
extra assembly or transition storage. Thus merging cannot
solve this fixed fast ingress by changing the mask.

For the four designated rows at 1,536 B, exhaustive search
with in-place assembly completes each in 344–348 ticks.
The causal rule also completes all four, with either the
same time or four additional ticks. Search does not give a
claim about all possible masks beyond these held rows.

With a separate assembler, the exhaustive search completes two
of these four held rows at 1,536 B, both in 355 ticks. The
corresponding causal control completes none of those four.
At 1,792 B, the separate-assembler exact search finds
feasible schedules for all four while the causal rule again
misses them. Thus the extra slot can impose a real
infeasibility under the certified menu, and the poor causal
coverage also reflects its choice rule. The 312 failures of
the causal separate-assembler policy across all 320 rows
cannot be classified as physically impossible.

## Reproduction

[The joint line replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50571425209)
tests the causal and exact controls. [The follow-up](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50571505963)
adds exact search with the separate working slot and produced
[result.json](result.json) from the
[source snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ltx-silu-coalesced-lines-20261220).

```sh
python3 scripts/ltx_silu_coalesced_lines.py --output /tmp/ltx-silu-coalesced-lines.json
```
