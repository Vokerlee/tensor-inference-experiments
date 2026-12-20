# Staged allocation at one Wan intake

The [common-prefix replay](../2026-12-20-wan-prefix-work-bound/README.md)
showed how a full incoming frame can force backing reads at the first
differing intake. This comparison checks whether a staged reservation
actually changes the best fixed placement. It uses the two Wan cases with
three identical leading frames. They share the temporal Winograd planes,
ordered inverse, normalization and storage formats. The two suffixes use
controlled substitutions of archived packed lengths.

Compare a contiguous 4,608 B landing against two modes that both receive
the same three 1,536 B portions, 128 ticks apart. For the paced modes,
reserve the entire destination with the first portion or reserve only the
portions already landing. The fourth frame is the only one paced.
Older eligible work may run in each gap on the same serial service. The
new frame becomes readable only after the third portion, so any gain
comes from changes to the old live state and its service rather than
partial contraction. Either paced route may send all three portions to
backing. Raw or packed frames remain exact. The two configurations keep
16 KiB with 32 B/tick local reads and 12 KiB with 128 B/tick local reads.

The logical search enumerates the feasible frame layout signatures
and their best completions, including each initial backing decision and
later pack or spill. Choose one signature across both suffixes by smallest
worst excess over the known-size burst deadlines, then by sum. The
schedule for a fixed signature may be retimed with per-suffix knowledge.
The independent per-suffix optimum and the continuous burst are separate
controls. Search addresses for the selected static witness in each suffix.
In staged mode permit fixed scatter destinations for the three equal
portions. The cost of the same bytes is included in the serial service.
This model has no extra descriptor or bank-conflict charge.

## Results

| Local read, arena | Fourth-frame intake | Known-size optima | Best common layout | Independently placed common witness |
| --- | --- | --- | --- | --- |
| 128 B/tick, 12 KiB | Burst | 3,445 / 3,448 | 3,445 / 3,450 | 3,445 / 3,450 |
| 128 B/tick, 12 KiB | Paced, reserved | 3,445 / 3,448 | 3,445 / 3,450 | 3,445 / 3,450 |
| 128 B/tick, 12 KiB | Paced, staged | 3,445 / 3,448 | 3,445 / 3,450 | 3,448 / 3,448 |
| 32 B/tick, 16 KiB | Burst | 4,592 / 4,868 | 4,868 / 4,868 | 4,868 / 4,868 |
| 32 B/tick, 16 KiB | Paced, reserved | 4,829 / 5,006 | 5,006 / 5,006 | 5,006 / 5,006 |
| 32 B/tick, 16 KiB | Paced, staged | 4,829 / 5,006 | 5,006 / 5,006 | 5,006 / 5,006 |

At 12 KiB, the best common logical layout spills the third frame
before receiving the fourth. It avoids backing the fourth with
each intake policy. The reserved and staged modes have the same
two logical times and the same minimax excess of two ticks.
The bounded address search for the attaining staged trace is
unresolved on one suffix. The next layout in rank order reaches
both outputs at 3,448 ticks with explicit addresses. This gap is
between the independently placed search traces. The reserved witness
can also serve as a staged witness by using adjacent portion slots
within its original reserved interval. Each portion then has a
shorter live interval at the same address, so the existing placement
still fits. The logical search finds no improvement from staging.

At 16 KiB both paced layouts are 138 ticks slower than the
fixed burst plan in both suffixes. They use the same total
backing traffic of 18,432 B as the burst. Staging lowers the first
portion's live peak by 3,072 B, but all 4,608 B are live after
the third portion. The complete paced peak stays 15,744 B
for both variants. The best common layout packs all three older
frames, receives frame four locally, and sends frame five to
backing throughout this matched comparison.

The two free gaps are 80 ticks each. Even with both operands packed,
the fastest eligible old-frame plane needs at least 90 ticks at the
faster read port. Packing the shortest old frame takes at least
126 ticks. Thus staging can offer room for an already eligible
inverse or vector step, but cannot use this gap to retire a raw
source through an entire remaining plane or pack. A compiler
should check which last reader can finish inside the gap before
selecting staged admission.

## Reproduction

```sh
python3 scripts/compare_wan_staged_admission.py --read-port 32 --output result-32.json
python3 scripts/compare_wan_staged_admission.py --read-port 128 --output result-128.json
```


[Archived schedules and addresses](result.json.gz) come from the
[128 B/tick job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50607432753)
and the [three 32 B/tick jobs](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50607850994).
For a smaller job, add `--mode burst`, `--mode reserved` or
`--mode staged`. Tested source
`snapshot/wan-staged-admission-20261220` includes the mode selector.
