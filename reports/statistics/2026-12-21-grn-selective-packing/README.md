# Selective exact packing at the GRN barrier

The [full-packing comparison](../2026-12-21-grn-lossless-root-barrier/README.md)
fits 40 KiB but delays the first FC2 result relative to raw backing.
This replay uses the same three archived blocks and exact BF16 codec.
It tests fixed suffix lengths, early reading into the existing normalized
row destination, and a per-record admission guard with exact backing
fallback. The first two rows stay raw and local. The guard checks the
current physical allocation with headroom for future workspace and
these mandatory source rows. It does not use a future packet size.

Select the two suffix lengths on block zero and keep them fixed on
the other blocks. The selected plan packs 61 heads and 37 suffixes.
Compare exact raw backing at the same cap, allowing separate head and
tail spills and the same early row read. Use the same price per transfer
and the existing two-term root unit. An optimistic knapsack bound
minimizes encoding and append work subject to saving 8,508 payload
bytes. It knows all encoded sizes, grants zero decode cost and takes
the first-row read off the critical path. It applies to no-backing
plans with the modeled codec and serialized encoder.

| Plan | Peak | First / final model ticks | Round-trip backing |
| --- | ---: | ---: | ---: |
| Selective packing with destination reuse | 40,668–40,924 B | 2,826 / 4,845 | 0 B |
| Static raw backing, 32 B/tick | 40,960 B | 2,793 / 4,877 | 16,384 B |
| Static raw backing, 256 B/tick | 40,960 B | 2,569 / 4,429 | 16,384 B |
| Guard with all packets falling back to raw size | 40,764 B | 2,966 / 5,064 | 17,408 B |

The old extra predecode buffer would exceed the cap on every block.
Reusing the normalized-row destination advances both outputs by three
ticks at no additional peak. The guard spills none of the archived
packets with the frozen policy. With all packets at raw size it
preserves capacity and exactness by backing some records, but does
not preserve the original deadlines.

The optimistic first-output bound is 2,820, 2,813 and 2,812 ticks
across the three blocks. Even knowing future packet sizes does not beat
the better 2,793-tick raw endpoint at either tested backing rate under
these encoder assumptions. Selective packing is a local-capacity and
traffic alternative. It finishes earlier at the slower backing rate
when only the final date matters. No native timing or unseen-input
deadline guarantee is claimed.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50698777947)
produced the [ledger](result.json.gz) and rechecked the original
dense-packing first, final and peak values.

```sh
python3 scripts/check_grn_selective_packing.py --output /tmp/result.json
```
