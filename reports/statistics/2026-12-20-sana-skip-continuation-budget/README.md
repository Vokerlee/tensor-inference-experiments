# The late rounded addition limits post-use SANA skip compression

The [exact SANA residual replay](../2026-12-20-sana-residual-bank-last-read/README.md)
showed how the same skip storage can carry the result after the
residual read. The [gated-carrier experiment](../2026-12-18-sana-gated-carrier/README.md)
compressed the matrix-output branch. This replay targets the
other edge of the same captured fork. The first reader still
receives the original BF16 operands for normalization and GLUMBConv.
Only after that exact read can the representation of the remaining
skip change. Its next reader consumes the rounded projection and
gate product, adds the skip, and rounds the result to BF16.

## Early quality contract

For a BF16 source word and its candidate reconstruction, enumerate
all finite BF16 values of the later addend. Take the largest
difference between the two rounded outputs. Use the same FP32
addition followed by BF16 round-to-nearest-even as the archived
aliasing comparison. The calculation grants the adversary an
independent addend per coordinate, so summing the squared maxima
is valid for the row and can be conservative for the actual
gated projection. A zero addend is in the set. Thus an exact
contract on all allowed continuations requires preserving each
source word's numerical value. Signed zeros are not distinguished
by this error metric. The finite reference does not reproduce a
fused native kernel or certify the subsequent network.

Select the least aligned payload among raw, per-panel INT8 and
per-panel INT4, using a power-of-two covering scale and nearest-even
quantization with the exact BF16 reconstruction declared in the
script. Admit only if the total squared bound is below the positive
row budget. Use one raw fallback in each 128-lane panel; dynamic
programming finds the minimum within this menu. The budgets have
amplitudes of 1/128 and 1/256 of the BF16 **source** norm. These
are research controls, not relative guarantees on the final residual
or production tolerances. An oracle that knows the archived later
product uses the same formats and budget. A zero-addend comparison
spends on reconstruction error alone, which does not account for
the final rounding of the sum.

The eight call indices are fixed at 0, 7, ..., 49 before evaluation.
Use every captured row in those calls. The gate and native projection
are read only for the oracle and verification. The exhaustive universal
table is a research bound with no claim of low-cost realization.

## Physical cut and bounded continuations

The raw reader uses one 256 B transaction payload per N128
panel. Pricing a 32 B physical allocation unit rounds INT8 to
160 B and INT4 to 96 B. After the first exact read, a transformed
panel needs a write and a late read. The optimistic traffic
floor gives the encoder the outgoing exact stream and omits any
extra read, setup, computation or buffer wait. Raw remains
resident and pays only a late read. This is a byte comparison
for one priced path, rather than a prediction of completion time
when its writes and reads use different resources.

The reversible control reuses the established exponent codec
on adjacent pairs of native BF16 panels. Any pair that does not
save an aligned line remains raw. The odd tail remains raw.
Every changed record decodes to its original words. The control
also accounts for one additional 256 B panel slot when the
decoded second panel has to wait for its consumer. Its settled
state and byte floor do not include overlap of old and new
allocations during the encode.

Test four hypothetical public contracts in which the absolute
rounded addend is capped at 0.25, 1, 4 or 16 in every coordinate.
For each cap re-evaluate the exact maximum over the smaller
finite set. A cap must be established before choosing a storage
format. Check how often the recorded continuations satisfy each
cap, and evaluate changed outputs even when the cap fails.
Coverage of the sampled calls provides no guarantee about later
inputs. The code neither clamps the projection nor assumes
free recovery from an out-of-contract continuation.

## Results

The exhaustive continuation contains 65,280 finite BF16 bit
patterns. At both tolerances, all 128 sampled rows keep every
panel raw without an early addend cap. The future-aware oracle
compresses all 128 rows, selecting median 1,536 aligned B at
1/128 and 1,728 B at 1/256, versus 2,304 B for raw. The budget
on the unrounded difference alone fails the finite receiver
check on 11 of 128 rows at 1/256. The oracle's compact
representations still increase the optimistic store-plus-read
traffic, because the menu chooses INT8 with its prices and
does not choose INT4 for these cases.

Reversible state is 1,824–1,920 B per row before the decoder
slot. Adding 256 B for that slot leaves a saving of 128–224 B
relative to one resident raw row, with the original always
recovered bitwise. Its ideal transform traffic rises to
3,392–3,584 B per row versus 2,304 B raw. This leaves an exact
capacity option after the first read, subject to transient
allocation and service, without evidence for a same-port time
reduction.

| Public cap on absolute addend | Traces within cap | Compressed within cap at 1/128 | Compressed within cap at 1/256 |
| ---: | ---: | ---: | ---: |
| 0.25 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 |
| 4 | 5 | 5 | 5 |
| 16 | 65 | 34 | 11 |

Every row within its assumed cap passes the finite receiver
check. The data also contain no budget violation when replaying
these policies outside their caps. Those rows still lack a
certificate. No protected compressed row from the cap cases
reduces the ideal store-plus-read byte count. Reopen narrow
storage if a separately justified continuation bound admits
denser codes, or if the capacity saving displaces a more
expensive access elsewhere in the graph.

## Reproduction

With the archive and pinned NumPy dependency, run
`python3 scripts/sana_skip_continuation_budget.py --output /tmp/sana-skip-continuation-budget.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50574599577)
produced the [result](result.json) from
`snapshot/sana-skip-continuation-budget-20261220`. Its unrestricted
policies and reversible byte records agree with the
[earlier replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50574438625).
