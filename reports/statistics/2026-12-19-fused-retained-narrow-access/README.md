# Streaming late E4M3 access from reversible history

The previous [packet replay](../2026-12-19-wan-reversible-packets/README.md)
charged a full BF16 temporary to the packed control. Here the control
interleaves sign, significand, and exponent offsets within each lane's
record. A bitmap and a tail of original words handle exceptions. The
decoder reconstructs and requantizes individual words with no BF16 staging
packet. The record carries the same two-byte covering exponent as the
E4M3 prefix. The fixed control holds literal BF16 with that exponent.
All three layouts retain access to exact BF16. The timed request in this
experiment is for the same E4M3 symbols from each layout.

The data are 216 history packets from 12 Wan temporal windows and 240
packets from six LTX projection inputs, including self-attention and
FFN at each of archived steps 0, 24 and 49 in block 0. LTX coverage is
the first captured input row of each call, with all K256 packets in
order. Packet formats recover identical BF16 words and yield byte-identical
E4M3 codes, with signed zero and exception controls.

## Service assumptions

The row or history is already retained when a narrow request becomes
ready. All layouts use 32-byte transactions, one read port, two staging
slots of 256 output bytes each, and a shared in-order issue stream. Test
32 to 256 B/tick, 32 to 256 fused decode-and-quantize lanes per tick,
and GEMM issue intervals from 1 to 16 ticks. A fused lane has one tick
of latency after its source bytes arrive. Prefix delivery bypasses
this stage. The two read orders are ascending address and an optimistic
order by first lane needed. Both assume the layout addresses are immediately
available, including exception-tail offsets. We charge the actual byte
intervals of the chosen layout and leave common weights, new operands,
compute and result handling outside the timed interval. The results are
model ticks to issue, conditional on already prepared packets, rather
than physical latency or native end-to-end speedup.

Early storage of the scale gives a one-pass, lane-wise software control.
If its scale were first computed at read time, some packets would require
the last lane to distinguish scales. The reader would need to preserve
prefix information or revisit it before producing the canonical codes.
The main comparison gives both layouts that metadata. Finding the
covering scale, choosing the lossless format, write traffic, and scheduling
the preparation before the request are not included in the issue ticks.

## Results

The table sums last-issue times over independent sequences. Both layouts
carry the original information and are compared for the same narrow
computation on the same sequences.

| Cohort | Port (B/tick) | Lanes/tick | Minimum issue gap | Fixed BF16 | Packed BF16 | E4M3 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wan | 32 | 256 | 1 | 3,684 | 2,500 | 1,944 |
| LTX | 32 | 256 | 1 | 4,086 | 3,075 | 2,160 |
| Wan | 128 | 256 | 1 | 1,092 | 736 | 648 |
| LTX | 128 | 256 | 1 | 1,206 | 902 | 720 |
| Wan | 256 | 256 | 1 | 660 | 444 | 432 |
| LTX | 256 | 256 | 1 | 726 | 486 | 480 |
| Wan | 256 | 256 | 16 | 3,312 | 3,300 | 3,288 |
| LTX | 256 | 256 | 16 | 3,768 | 3,762 | 3,756 |

With ascending addresses, a 128 B/tick port and 256 vector lanes, the
prefix reduced last-issue time by 1–19 ticks per Wan window and 13–65
ticks per LTX sequence. At 256 B/tick and 256 lanes it saved exactly one
tick per stream, including when a 16-tick issue gap dominates. The
advanced first issue accounts for that gap. A shared producer or
weight-ready constraint that hides this startup difference could make
the observed issue times equal.

Narrow history reads were 62,208 versus 79,616 aligned bytes in Wan,
and 69,120 versus 98,208 aligned bytes in LTX, comparing prefix with
packed BF16. The corresponding retained footprints were 87,168 versus
79,616 bytes summed over the Wan sequences, and 108,128 versus 98,208
bytes in LTX. Thus direct access spends more resident capacity while
using fewer read transactions in these cohorts.

Under an equal Wan cap of 13 KiB, both packed layouts fit all windows
in this post-preparation model. This charges both staging slots and
4,608 bytes for the incoming frame. At 12 KiB, both fit six windows,
packed BF16 alone fits two more, and neither fits the other four. The
fixed raw control with inline scales needs 14,912 bytes. Its per-packet
alignment is a cost of the chosen header layout. Even with that
overhead removed, raw BF16 lanes alone occupy 9,216 history bytes,
exceeding the 13 KiB cap with the same incoming frame and staging.
These checks do not certify packing-time capacity.

The access tradeoff transfers from Wan convolution history to archived
LTX projection operands. The experiment controls the requested
arithmetic. It leaves downstream error admission on LTX, preparation
costs, bank conflicts and measured performance open.

## Reproduction

```sh
python3 scripts/audit_retained_narrow_service.py --output /tmp/retained-service.json.gz
```

[Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50419724692),
[result capsule](evidence.zip), and [hosted log](hosted-log.json.gz).
The capsule SHA-256 is
`2d9a1d1fb7f399e3a7e5126bd7fbd79e6d1d10f3c2489b109d0d40aafae14ceb`.
