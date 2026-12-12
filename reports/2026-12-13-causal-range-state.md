# Exact causal group codes with explicitly priced discovery

A fixed announced family of consumer groups can share a streaming state
that releases each original BF16 word after encoding and still returns its
direct completed-current-range POTINT4/INT8 codes. The fixed finite test
passed independent replay, including every intermediate state and logical
access. This is a correctness/access-model result, not an energy improvement.

[Complete evidence](statistics/2026-12-13-causal-range-state/README.md), source
`d7dd127466ca5330d068c3efbbc7909cc8e4a668`,
[hosted run 49030566878](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49030566878).

## Coverage and validation

The complete finite domain contains 32,640 nonnegative finite BF16 magnitude
words. Their minimal containing INT8/INT4 power-of-two step pairs occupy
521 states; restricting to normal BF16 values and zero gives 510. This is an
integer-code observation contract. FTZ and extreme reconstruction overflow
are separate issues.

All 109 covering families on three coordinates, every assignment from the
fixed vocabulary `{0, 3/4, -5/4, 129/2, 254}`, and all six arrival orders
give 81,750 streams. Nineteen additional fixed controls cover row/column groups,
channel sharing, length-3 windows, atom capacity splitting, unchanged-minimum
owner transfers, inactive/reactivated atoms, extreme magnitudes and midpoint
rounding. All 81,769 streams and 795,245 header/arrival stages are preserved.
The full event replay includes 19,924 owner events, 14,399 scalar recodings and
137,906 naive group-member scans. These are counts on the stated artificial
domain, not network frequencies or hardware-cycle measurements.

The independent auditor imports no producer grouping, rounding, header or
update algorithm. It queries original BF16 values with exact Fractions,
models owners with Python lists, and checks every snapshot and primitive
access against the retained pointer implementation. It also checks all
final raw-source codes and batch carrier states, per-coordinate recoding
limits and per-atom owner-event bounds. Seven tests reject malformed domains,
unsupported menus and changed source/header/state/list/cost/query evidence.

## Mechanism and measured logical inventories

The live algorithm retains nearest-even codes with continuation bits, group
step-pair headers, active bitmaps and lists of atoms owned by a group attaining
their minimum incident INT8 step. A growing owner step triggers only its
owned active atoms. Equal-minimum owner transfers do not recode scalar data.
Stored sources and per-value exponent labels are absent from the live state;
offline trace/oracle data do not participate in its decisions.

The table gives retained-array bits, excluding the separately itemized layout
tables and working fields. Bitmap alignment rounds each atom's mask to 32 bits.
Raw buffering includes the same live consumer headers. Batch final arrays
use 9 bits per value after the complete source has been buffered and encoded.

| Forward-order control | Indexed arrays | With aligned bitmaps | Raw arrays | Batch final arrays |
|---|---:|---:|---:|---:|
| 4×4 row/column groups, one channel | 360 | 856 | 336 | 224 |
| 4×4 row/column groups, 32 channels | 5320 | 5320 | 8272 | 4688 |
| Sixteen positions, length-3 windows, 8 channels | 1570 | 1954 | 2188 | 1292 |
| One 256-coordinate group, 32-value atoms | 2606 | 2606 | 4106 | 2314 |

The singleton control already loses at the array level. The 32-channel
control appears smaller only before indexed-only layout costs: its explicit
coordinate-to-atom-position table alone costs 5120 bits. Other indexed-only
fields are also retained in the report. Thus this table-based implementation
does not demonstrate a net state benefit even in that seemingly favourable
case. Deriving affine addresses instead would change storage and execution
costs and requires an actual implementation; the prototype does not get it
for free.

The owner index also has a service price. For the 32-channel forward control,
naive scans number 2560 and owner events 20. Both methods recode 86 scalar states;
state reads change only from 1155 to 1110 and minimum-header reads from 2456 to 2288.
The indexed method additionally performs 532 bitmap reads, 334 bitmap writes and
its recorded pointer operations. Avoided member scans cannot be reported as
equally expensive avoided state reads. Reversing the source order reduces
the naive scans to 384 and scalar recodings to 19 without changing retained-array
sizes. There is no universal timing or energy winner in these inventories.

## Scope and reproducibility limits

The full numerical check uses fixed known groups, one source version,
monotone prefix ranges, serial header updates and non-finer dyadic queries.
The API rejects new source versions, mutable-window requests, new groups,
finer levels and clipped carrier replacement. It supplies neither arbitrary
source recovery nor values for a new mixing consumer or HIGH-precision repair.

Array bits, explicit static table fields and named control temporaries are
reported separately. They do not prove a packed hardware implementation or
a complete arithmetic-workspace/register allocation. Software exact arithmetic
is the verification model; physical ports, transactions, numerical lowering,
alignment and downstream vector-unit obligations remain unpaid design work.
No models, weights, neural inputs or additional matrix products were used.

The first run's numerical checks passed but full evidence exceeded 8 MiB.
Its complete failure log is retained. The successful run changed only
lossless encoding and verified exact reproduction of the first gzip bytes.
The fixed source domain and limits remained unchanged: 512 MiB memory,
180 CPU seconds, 200 wall seconds per numerical step, an 8-minute job and an
8 MiB capsule. The successful hosted producer used 35.87 CPU seconds,
35.97 wall seconds and 187928 KiB RSS; the independent audit used 35.18 CPU
seconds, 35.29 wall seconds and 224012 KiB RSS.
These are job-resource observations, not target-chip performance.
