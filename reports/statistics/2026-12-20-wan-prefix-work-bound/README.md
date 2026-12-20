# Screening common Wan prefixes by compulsory work

The [attention replay](../2026-12-20-contract-address-windows/README.md)
rejects some speculative packet plans by checking whether their accepted
and fallback routes admit the same physical prefix. This test transfers the
test of shared actions to a different graph. A temporal Winograd cut
uses several frames per transform plane, followed by ordered inverse
transforms and RMS normalization. An early decision concerns storing a
frame raw, packing it losslessly or backing it. The resulting state
constrains both continuations.

## Fixed controls

Reuse the six splice cases from the
[Wan observation deadline study](../2026-12-20-wan-frame-observation-deadline/README.md).
Each pair gives the two worlds identical sizes for the first one, two or
three frames. The remaining sizes in one world come from a different
archived span. The two configurations use 640-tick intake spacing,
16 KiB with a 32 B/tick read port, or 12 KiB with a 128 B/tick read port.
Operations, arithmetic and capacities stay fixed in both worlds. The
test grants free disclosure of the entire remaining size vector at the
first differing intake. This supplies an optimistic deadline test of
a proposed prefix.

Enumerate the exact reachable logical states before disclosure once per
pair. A state records the completed jobs and the current frame
representations. Hold it fixed across both continuations. Compare three
tests at the archived per-world optimum. This target asks which early
states preserve the full value of the independent schedules.

1. Charge all remaining serialized arithmetic, incoming-frame service
   and a lower bound on reads of each retained or future frame.
2. Repeat that bound after each future landing, keeping only work that
   cannot begin before the landing. Propagate the dependency through each
   inverse and vector stage. The largest of the bounds is the necessary
   completion time. These later windows account for forced idle time.
3. At disclosure, check whether a raw landing fits in the fixed live
   state. If it does not, charge the extra reads of the incoming frame
   from backing in the work bound. There are no free ticks between
   disclosure and this intake in the chosen model.
4. Compute exact logical feasibility by backward continuation search.

For a raw frame, the bound chooses the cheaper of all-raw reads and a
single pack plus all packed reads. An intermediate raw-to-packed choice
cannot reduce that lower bound. After a later landing, the bound grants
free packing of frames that had already landed. It retains the charged
reads for frames already backed or packed at disclosure. All tests are
at fixed exact arithmetic. The first two tests relax storage and the
ordering of remaining operations. The exact logical test checks aggregate
live bytes and scheduling. Selecting addresses for a physical realization
requires a separate check.

## Results

The table counts prefix states admitted for both worlds.

| Read B/tick, arena | Equal frames | Reachable | Total work | Intake windows | With compulsory backing | Exact logical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32, 16 KiB | 1 | 3 | 3 | 3 | 3 | 2 |
| 32, 16 KiB | 2 | 9 | 6 | 6 | 6 | 1 |
| 32, 16 KiB | 3 | 71 | 19 | 19 | 11 | 3 |
| 128, 12 KiB | 1 | 3 | 3 | 3 | 3 | 2 |
| 128, 12 KiB | 2 | 8 | 8 | 8 | 8 | 3 |
| 128, 12 KiB | 3 | 135 | 97 | 97 | 34 | 14 |

Release windows add no exclusions over total work in these six pairs.
Compulsory backing adds exclusions at three equal frames in both
configurations. All exactly feasible prefixes survive every bound.
For example, at 12 KiB the state with three arrivals, no completed
jobs, and only frame zero backed has a window bound equal to the
two deadlines (3,445 and 3,448 ticks). Two other raw frames still
occupy the arena. The scratch and the next raw frame would require
14,848 B. Backing that frame brings the bound to 3,888 ticks in
both worlds. This one capacity check rejects the candidate.

The cheap screen still admits 20 extra common candidates at 12 KiB
and eight at 16 KiB after three equal frames. Use it ahead of the
scheduler. Every pair retains at least one exactly feasible logical
prefix, so this instance establishes a pruning benefit and supplies no
impossibility result for the overall adaptive decision. The result is
independent of the attention graph and reuses the known Wan capture
with controlled suffix changes. Exact logical feasibility leaves timing
of a real observer and concrete addresses open.

## Reproduction

```sh
python3 scripts/compare_wan_prefix_work_bound.py --output result.json
```

The [compressed report data](result.json.gz) include unchanged archived
deadlines, the per-state lower bounds and exact per-world viability.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50606882439)
used source snapshot `snapshot/wan-prefix-work-20261220`.
