# Exact SANA storage with shared argument-port service

The normalized rows of a SANA residual cut feed repeated Q, K and V
reads. The raw residual also has its own export deadline. This replay
asks whether the previously tested exact row codec saves time when
its writes share the argument port with matrix reads and RHS
loading, with both deadlines protected.

The normalized row fixture reconstructs each 2,304-byte BF16 record
from 1,792 stored bytes. The event model charges nine vector ticks per
encode and per required decode. Raw and packed transfers reserve the
same modeled ports. The decoded stores target the argument addresses
of the matrix reader. The replay checks eviction against the final
read and verifies the raw baseline against its archived completion
digest. The contiguous-transfer case charges one tick per run,
including for raw storage. The grouped-DMA case is an optimistic
descriptor control. The Q/K suffix is identical across candidates.

| DMA bytes per tick | Static plan | Raw export | First complete QKV tile | Final export | Final export after normalization fence | Peak result bytes |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Raw BF16, cohort, 128 queue slots, contiguous | 1,198,176 | 2,219,739 | 2,851,681 | 1,644,289 | 2,095,360 |
| 32 | Packed, cohort, 128 queue slots, contiguous | 1,193,719 | 2,145,217 | 2,764,743 | 1,570,903 | 2,096,896 |
| 256 | Raw BF16, backed, complete K, contiguous | 495,324 | 1,047,099 | 1,243,585 | 748,179 | 333,312 |
| 256 | Fixed mixed formats, complete K, contiguous | 482,081 | 1,036,799 | 1,234,937 | 752,751 | 2,095,872 |

At 32 B/tick, the 128-slot packed schedule saves 86,938 modeled
ticks (3.05%) over the strongest tested contiguous raw schedule
while meeting both raw reference deadlines. Of these, 73,386 are
saved after the last normalization output. The two-slot schedule has
a shorter total duration but exports its raw residual at 1,218,503,
after the raw reference's 1,198,176. The separate DMA-to-vector
feeder in the [coupled transfer study](../2026-12-20-sana-qkv-coupled-transfer/README.md)
finishes at 2,829,814 ticks with a different data route.

At 256 B/tick, grouped DMA gives 748,143 ticks after normalization
in both the mixed-format and best raw schedules. With contiguous
runs, mixed storage saves 8,648 ticks end to end but adds 4,572 ticks
after normalization and reserves 1,762,560 extra result bytes.
The gain comes before the fence as the upstream schedule changes.
The equal-placement grouped raw control also takes 748,143 ticks
after the fence. This case provides no evidence of a faster QKV
phase or an advantage from selecting precision at runtime.

The model represents port contention and addressed transfers.
It assumes the declared codec throughput and does not resolve all
physical SRAM bank conflicts. The BF16 equality applies to the
normalized-row fixture. Native next-block modulation and full-network
quality have not been evaluated. These values are analytical
schedule outputs, not GPU timings or hardware measurements.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50661322299)
used source revision `86d447a70b16b49590b0a8749e1744419c638b46`.
[Archived results](result.json.gz) include service totals, input
digests, queue and format controls, and completion digests. Reproduce
from the repository root with:

```sh
python3 scripts/check_sana_coupled_codec.py --ports narrow --output /tmp/sana-narrow.json
python3 scripts/check_sana_coupled_codec.py --ports wide --output /tmp/sana-wide.json
```
