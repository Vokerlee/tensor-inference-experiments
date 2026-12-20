# Leasing an unused LTX result range to raw ingress

The [physical layout](../2026-12-20-ltx-physical-result-layout/README.md)
retains four cold passes per convolution by using geometric padding
omission in the input FIFO and exact reuse of transformed result
addresses. The separate-argument raw layout takes five passes. This
replay tests whether the real raw input FIFO can temporarily use
result SRAM before the existing inverse transform, while preserving
both 2 MiB limits. The LTX ring schedule gives explicit admission and
pop times for the competing client.

## Resource and deadline comparison

Use both archived first-upsample convolutions, the four contiguous
12-patch groups, their original input release and ring-capture times,
and both existing GEMM orders. Verify the raw FIFO size and the ring
schedule checksum against the fixed-geometry studies, which use the
same source clock and logically insert zero padding. Keep all raw
input stripes in this alternative. Compare the number of cold RHS
passes and the old exact geometric time, with the same direct reads,
address issue price and inverse arithmetic.

Maximize the raw FIFO in argument SRAM while leaving room for the
same explicit ring, capture, argument, staging and RHS regions. Try
the published RHS credits and page alignments at each layer. Put the
first spatial output at the end of result SRAM, after the transformed
planes, retained residual and reserved 4 KiB neighbor queue. This
preserves the full result footprint once the first spatial output is
written. Before inverse starts, the interval from that first spatial
address to the arena end may serve as a continuous FIFO extension.
The rest of the transform outputs retain their existing address
assignment. Every borrowed stripe must be popped before the first
possible inverse write. No change to floating-point arithmetic is
made by moving intact 256 B records.

Start with an address bound on the static tail and on the larger
pre-inverse tail. For fitting candidates, walk the fixed FIFO
admissions and pops. Prefer free local stripes. When local storage
fills, use a free stripe in the result extension only if both its
admission and pop ticks are idle on the 256 B/tick result port.
Price each borrowed stripe as an additional write and read on that
port and audit conflicts against all replayed result feedback and
writes, as well as against other borrowed stripes. Local FIFO retains
the original bypass and simultaneous pop/push assumptions. This is
a witness for the fixed clocks and assignment rule. A failure alone
would leave other assignments or retimings open. The modeled bridge
assumes the raw ingress can target result SRAM and the borrowed
stripe can feed the original ring at the required times, with no
extra service beyond those two port uses. This interface is a design
condition, not a feature already available on the target device.

## Results

The raw FIFO needs 1,253,376 B per batch. With two RHS slots the
page-aligned argument layout keeps 1,097,728 B of that FIFO locally
and needs 155,648 B (152 KiB) from result SRAM. The static result tail
is only 143,360 B. Moving the first spatial output after the other
regions makes a continuous 176,128 B available before the inverse.
Three RHS slots need 192,512 B of borrowing and are excluded by that
larger tail in this layout. Both convolutions have the same limits.

| Exact route | Cold passes per convolution | First convolution and bridge | Final pair |
| --- | ---: | ---: | ---: |
| Published raw input and separate arenas, with exact alias | 5 | 1,764,254 | 3,516,220 |
| Raw FIFO lease, verified plane-major order | 4 | 1,692,536 | 3,372,784 |
| Published geometric FIFO with exact alias | 4 | 1,638,986 | 3,265,684 |

At two RHS slots, the plane-major witness uses 608 borrowed stripes.
They add 311,296 B of result-port transfers per batch, excluding any
unmodeled bridge costs. The last borrowed read is at tick 193,210
and the inverse starts at 344,018. This preserves the first output's
actual address ownership. While the alternative saves a cold pass
against raw separate arenas, the geometric FIFO remains faster by
107,100 model ticks over the pair.

The faster K-major order with two RHS slots has enough total bytes,
but the tested assignment hits occupied result service at admission
4,958 or its planned pop. A relaxed per-stripe bound that forbids
borrowing whenever either endpoint is busy forces at most 52 stripes
into local memory on these clocks. That bound is below local capacity
and leaves a different assignment open. Even granting K-major free
conflict resolution at the same fixed clocks and RHS credit, it takes
1,614,800 ticks per convolution before bridge or join, 390 more than
the published geometric route. Those times favor retaining
its padding omission. The address lease offers a concrete four-pass
raw alternative when such omission is unavailable, contingent on
physical access to the result port and an unchanged raw receiver.

## Reproduction

[Recorded address and port checks](result.json) from
[hosted CPU run 50683100540](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50683100540).
Tested source snapshot `snapshot/ltx-result-fifo-lease-20261220`.

```sh
python3 scripts/check_ltx_result_fifo_lease.py --output /tmp/result.json
```
