# Bank-local reassignment after a SANA residual's last read

The [Wan address audit](../2026-12-20-wan-launch-overwrite/README.md)
saves a word by writing a matrix result over the retired input.
SANA has a different ownership boundary. An old skip and a
matrix panel feed a pointwise residual. A controlled extra
reader may need the original skip after the residual is ready.
The [injected reader comparison](../2026-12-20-route-evidence-binding/README.md)
already prices delaying the write at its own address or using
a completely separate output range. The [capture comparison](../2026-12-20-shared-original-capture/README.md)
also saves the old word in staging. Here the new alternative
is to write to a different free word on the same bank.

## Matched controls

Use the six existing pairs of skip panel and added-reader
release. Keep the two single-access banks, original
projection arrivals, ordered join reads and writes, BF16 math,
staging capacity choices, two-word projection queue and
downstream row drains. The extra reader consumes the original
BF16 skip and uses its original bank. It does not write
another word. The study keeps the existing controlled branch
and makes no change to the native SANA graph.

For every capacity profile use both existing alternating
stripes, and the same-bank control. Search all legal ordered
read, write and drain interleavings. Compare two added static
address menus.

- **Preceding address.** Use the last skip address on the
  same bank, with an explicit spare for the first output on
  each used bank. A pending added reader keeps that previous
  address unavailable even after its residual read.
- **Bank-local pool.** At each write, the scheduler may use
  any free word in its bank. Derive the number of occupied
  words from unread original skips, any skip retained for the
  added reader and undrained results. All slots on that bank
  are equivalent for the declared single-access service.
  Instantiate exact addresses on the resulting static
  dispatch calendar, and verify identities of both reads
  and every output drain. The scheduler does not move live
  values or add a read.

Audit each output only after its old owner has had its last
required read. The rule checks the actual serviced time of
the added read, not only its release. The resulting addresses
and bank selection can be fixed at compilation. The states
and captures retain the parent arithmetic and layout evidence.
This experiment checks data identities and service without
rerunning the network's numerical accuracy.

Search under 5,632 B and 5,888 B, counting scratch, projection
queue and all address slots in each bank. Calibrate on the
known 32-tick residual with no extra reader and compare with
the archived retimed own-address, explicit reread, fanout
and separate-allocation results. The primary metric is
completion under the original 32-tick deadline at equal
capacity. A result can improve the storage-only control
without improving on a capture path at the same deadline.

## Results

The no-reader calibration reproduces 32 ticks. The bank-local
pool achieves it within 5,632 B. The preceding-address witness
uses the archived 6,144 B at the same time. With the injected
reader, the finite pool search gives these completions.

| Added reader, panel and ready tick | Own address | Fanout | Pool at 5,632 B | Pool at 5,888 B |
|---|---:|---:|---:|---:|
| 0 at 1 | 34 | 32 | 33 | 32 |
| 0 at 2 | Infeasible | 32 | 33 | 32 |
| 8 at 9 | 34 | 32 | 33 | 32 |
| 8 at 10 | Infeasible | 32 | 33 | 32 |
| 17 at 22 | 33 | 33 | 32 | 32 |
| 17 at 23 | 34 | 33 | 32 | 32 |

The own-address and fanout columns use the 5,632 B budget.
The fully separate layout takes 32 ticks at 10,240 B in every
row. The preceding-address control at 5,888 B uses one
staging word and both bank spares. Its best completions are
35 ticks in the first four cases and 33 in the last two.
It does not meet 32 ticks.

At 5,632 B and panel 17, the pool retains the original skip
and uses a bank-local word freed by an earlier output drain.
The selected witness performs the added read on tick 30 and
finishes in 32 ticks for either release. Thus it outperforms
the 33-tick fanout at the same capacity with no saved copy,
while earlier panels still favor fanout. With a 256 B larger
budget the pool can also meet 32 ticks for the earlier panels.

## Protecting the reader itself

The previous targets constrain total completion and give the
added read a release. Retest with service required in its
release tick or at most one tick later. Retune the original
delay, explicit capture, fanout and separate placement against
that same requirement.

With service required in the release tick, no bank-local
placement finishes in 32 ticks at either small budget. The
full separate layout also fails that combined target. The
shared bank must actually execute the read during a busy
tick. A free address does not provide another access port.

With one extra service tick at 5,632 B, exactly one case
meets both deadlines with bank-local reassignment (panel 17
released at 23 and read at 24). Its retimed fanout control
needs 33 ticks. Fanout reaches 32 ticks in a different case
(panel 8 released at 10), whereas the pool needs 35.
At 5,888 B, adding a word does not improve the pool's count
under that prompt deadline. Fanout reaches 32 ticks in three
cases there. These results identify a setting where static
reassignment is sufficient and a setting where earlier
capture and a second read path are useful, at equal arithmetic.
They apply to the fixed projection rate and bank calendars.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50658700835)
used Python 3.12.16 and NumPy 2.5.4 from
[snapshot/sana-reusable-address-pool-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/96ab86e70b99f5a16892d1edfde933d669345217).
The [result ledger](result.json.gz) includes the bank budgets,
completed calendars, verified original skip lifetimes, actual
additional read times and hashes of the parent records.

```sh
python3 scripts/check_sana_reusable_address_pool.py --output /tmp/sana-address-pool.json
```
