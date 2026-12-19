# Preparation lead for a reversible two-reader history

The [reversible Wan packet comparison](../2026-12-19-wan-reversible-packets/README.md)
and [fused narrow access replay](../2026-12-19-fused-retained-narrow-access/README.md)
compare prepared representations. This replay charges preparation after
the last read by the first wide output and before the next frame arrives.
It reuses the 12 captured windows and recovers the prior per-packet
representations by their archived digests. Both packed formats preserve
the same BF16 values and support the same canonical narrow inputs. A
request identifies the wide or narrow direct contraction; this is a
storage and issue comparison, not a precision-admission test.

## Boundary and controls

The incoming frame arrives as a complete 4,608 B reservation. The two
retained frames start with eighteen raw packets of 512 bytes each. A
descriptor table occupies 64 B in every plan. Two 512 B slots serve the
later consumer under either request. During conversion a packet keeps
its raw words, a 512 B scratch slot and the aligned destination live.
The shared port charges source reads and destination writes in 32 B
units. A serial optimistic charge of one 256-lane pass covers an encoder
after its geometry is known. The finite encoder selection and physical
setup cost can increase this service. The online control accounts for
the scan even when a candidate stays raw, and charges two passes if
both encoders are tried. It selects a layout from the current packet in
source order and stops as soon as the target arena is feasible.

The offline frontier enumerates raw retention, exponent packing and
a readable E4M3 prefix, with a choice to keep each packet raw. It finds
the minimum preparation lead at the cap and tests that the corresponding
late service completes no later than its raw reference. It reports an
additional optimistic lower bound with free vector work and hindsight
selection, so the minimum charged lead is not confused with an
observation available at issue time. With an undisclosed command, one
representation must satisfy both late references. All variants retain
the exact BF16 fallback.

The serial late service charges a read, optional decode and an issue
marker per packet. The two-slot variant permits the next read to overlap
an independent one-tick decode. At the tested rates each read lasts at
least two ticks. The program checks the resulting absolute last-issue
times by replaying the two-slot dependencies for selected plans.

## Required lead

At the declared arrival boundary raw history and the new frame occupy
14,912 B with staging. With a 13 KiB arena, the two-slot fallback results
for an undisclosed command are as follows.

| Port (B/tick) | Packing family | Feasible windows | Minimum port-only lead | Causal lead |
|---:|---|---:|---:|---:|
| 32 | Exponent | 12/12 | 200–493 | 246–510 |
| 32 | E4M3-prefix | 6/12 | 200 | 280 |
| 32 | Either per packet | 12/12 | 200–493 | 255–527 |
| 128 | Exponent | 12/12 | 56–136 | 72–153 |
| 128 | E4M3-prefix | 6/12 | 56 | 84 |
| 128 | Either per packet | 12/12 | 56–136 | 81–170 |

At 128 B/tick a serialized late read with free format choice fits 12/12
windows when the request is known to be narrow, but 8/12 when both modes
must keep the raw deadline. Two stages recover 12/12 in both cases.
In this model the apparent need for early command knowledge was caused
by serialized decode. At 12 KiB, even the strongest packing family can
satisfy only six windows. At 14 KiB all 12 are feasible and some need
substantially less lead. The per-window lead distributions are in the
[result](evidence.zip). No arrival lag of this size is established for
the native Wan execution.

## Early FP32 partials as a strong control

The retained packets also have a finite final use in this two-output cut.
If the compiled K order allows their original contributions to issue
early, the plan can preserve the FP32 partial instead of its input.
For an undisclosed wide or narrow request the optimistic control keeps
both distinct FP32 partial states, 512 B each for one N128 output panel.
It charges a read of each consumed packet, narrow casting, two BF16
K128 issues, one narrow K256 issue and both state stores. Only the
chosen FP32 state is read later. This does not substitute one branch's
arithmetic for the other. The ledger presumes resident weights,
one exposed issue tick per block and sufficient independent accumulator
contexts; it does not simulate their switching or verify longer native
accumulations numerically.

At 13 KiB this control processes the first six history packets and
fits both fallbacks with 152 ticks at 32 B/tick or 56 at 128 B/tick.
At 12 KiB it processes eight with leads of 192 and 72 respectively.
Those leads are below the successful per-window packing minima in the
32 B/tick cases at both caps. At 128 B/tick and 13 KiB the earliest
packing port-only bound ties the 56-tick control. At 14 KiB the
packing frontier sometimes needs less lead. The comparison identifies
why the reversible codec is insufficient as a sole baseline:
discarding an operand after computing all remaining requested
contributions is a different legal way to release its storage.
Any additional downstream reader, another output panel, or the absence
of spare early matrix issues raises the partial-state cost or prevents
that release.

## Reproduction and limits

[Hosted run 50547365928](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50547365928)
records 48 window/port/late-service instances that bind the archived
packet evidence and preserve packing frontiers and per-request controls.

```sh
python scripts/wan_history_preparation_deadline.py \
    --archive reports/statistics/2026-12-19-wan-reversible-packets/evidence.zip \
    --output results/wan-history-preparation
```

All results refer to the committed two-output cut and to declared
model service. Streaming admission of the incoming frame, additional
readers, matrix availability, arbitration during the earlier output
and physical codec rates are outside the measured evidence.
