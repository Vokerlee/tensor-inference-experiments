# First-write coordinate state as a stronger numerical and service control

A first contribution can initialize a coordinate directly instead of reading
and adding a stored positive zero. The new control avoids payload initialization
and the first state read/widen, while preserving the explicit FP32-add/typed-store
recurrence. It pays zero handling, validity and ownership work. This is a
stronger baseline for subsequent scheduling experiments, not a new quantizer.

## Exact arithmetic boundary

The reference initializes each coordinate with positive zero, adds each scaled
FP32 K contribution and rounds to FP32, FP16 or BF16 backing. On the first
contribution, copying a negative FP32 zero would differ from adding positive
zero under round-to-nearest-even. The bypass therefore tests and clears FP32
zeros before the typed store. Negative nonzero values that subsequently round
to typed negative zero retain their sign. No typed result is canonicalized
after rounding; later contributions use the original load/add/store path.

`CoordinateState(initialization="first-write")` allocates uninitialized backing
and explicitly tracks complete-plane validity. Loads and materialization reject
unwritten planes; failed format admission leaves the words and validity intact.
No unwritten contents influence the first update. The host owns and counts one
byte per validity flag and one byte per mask lane, in addition to the existing
update and rounding scratch. These arrays are not a physical register design.
Both ordered inverse layouts and the global packed receiver expose the control;
the legacy complex receiver rejects it.

Independent Torch recurrence tests cover all three formats, signed zeros,
subnormals, underflow, overflow admission, recurrent updates and N tails.
Native tests retain complete source/panel encodings, products, literal inverse
order and output words for all three packed layouts, including all-zero inputs.
Scheduled arithmetic is separately executed against a serial Torch recurrence.

## Frozen operator evidence

All48 existing captured operators were replayed with row-wise inversion in
FP32, FP16 and BF16 state:144 paired comparisons. Every pair matches complete
output words, source codes/scales, panel support and unrelated work. Metrics
and per-region SSE are preserved. No new input, model or output tensor archive
is produced. This is frozen-operator evidence, not a new full current-model
forward or population-quality measurement.

For R common4x4 output regions and N valid outputs, each comparison initializes
36RN coordinate values over the column lifetimes. The first-write control
removes36RN typed initialization writes,36RN first-update reads and, for narrow
state,36RN first-update widenings. The typed update writes and inverse reads
remain. Each first contribution additionally pays a zero test and select;
subsequent K additions, all46 operand forms and all ordinary128-FP32 returns
are unchanged. Validity/control storage and operations are not free.

## Finite service using actual current return streams

The source is the [executed joint-budget campaign](2026-12-08-joint-cohort-execution.md),
whose plans and headers are independently checked before selecting the same
three shape/support witnesses. No network is rerun. The comparison retains
four inverse engines, four arithmetic opportunities, two dedicated conversion
opportunities,32 return packets and the same state/prefix/spatial ports.
All K updates drain before a column inverse; no phase overlap is credited.

First acquire consumes one finite metadata-control opportunity, checks the
cell version and locks it until store. Zero test and select each consume an
arithmetic opportunity, or an explicitly separate zero-processing opportunity.
A predicate remains live between them:32 packets reserve512 bytes of fixed
128-lane predicate capacity, even for an N tail. The incremental result-arena
check fits all three recorded cohorts. This check is not a new independent
complete admission proof; the original plans remain unchanged. Common metadata
setup, source/statistics, weight setup, final bias/retirement and shared vector
users remain outside both consumer schedules.

| Current call / R / K groups | Explicit zero: init + update + inverse | First write, shared zero: init + update + inverse | First write, dedicated zero capacity1 |
|---|---:|---:|---:|
| conv_in /1 /1 | 36 +107 +285 =428 | 0 +107 +285 =392 | 392 |
| up_blocks.1.1.conv1 /92 /1 | 3,312 +4,834 +7,368 =15,514 | 0 +4,882 +7,368 =12,250 | 14,459 |
| up_blocks.4.0.conv /4 /4 | 144 +794 +443 =1,381 | 0 +796 +443 =1,239 | 1,238 |

For the92-region witness, the shared-zero strict sum falls21.04%, despite a
small increase in update schedule length. The removed initialization phase
accounts for the improvement. The dedicated capacity1 path takes7,091 update
opportunities, versus4,882 with shared capacity4: moving an operation to a
narrower separate resource can introduce a bottleneck. A dedicated block is
not intrinsically faster, and its area/power is additional.

Numbers are abstract unit-latency service opportunities, not target-chip clocks,
optimal schedules or end-to-end speed/energy. Queue backpressure, actual
synthesized-zero packets, prefix ownership, versions, subsequent K updates and
all real returns are kept. First-write validity is a numerical/API requirement;
the service model instead uses descriptor first-group information and existing
version ownership plus its declared control port. It does not assert that the
host byte masks are the physical implementation.

## Prior boundary and reproduction

The official [NVDLA CACC working flow](https://nvdla.org/hw/v1/ias/unit_description.html#convolution-accumulator)
already selects zero as the prior sum for a first stripe. Its description still
includes prefetch, addition and assembly SRAM writes; it does not prove that
all first-stripe reads or initialization writes are suppressed. Generic first
contribution initialization is a known control. The present contribution is
its explicit numerical comparison and finite-cost inclusion in this experiment,
not a claim that first-write accumulation or zero selection is novel.

[Statistics and hashes](statistics/2026-12-08-first-write-control/README.md)
preserve the paired frozen work, metrics, current-header service variants and
bounded resources. Source snapshot:
`snapshot/first-write-control-source-2026-12-08`. Reproduction entry point:
`probe_first_write_control.py --parent ... --current ... --output ...`.
The report records all source hashes, input identities and exact source paths.

The full scoped regression passes1,427 tests, with two existing dependency
warnings. Jobs use3GiB hard memory,2.5GiB soft memory, no swap, two CPUs and a
live4GiB Windows-host free-space guard. Peak recorded cgroup memory is
2,431,283,200 bytes; soft/hard-limit and OOM counters remain zero in these jobs.
Host timings are not simulated hardware timings.
