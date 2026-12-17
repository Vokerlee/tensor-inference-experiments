# Packed operand placement with exact wide deadlines

This replay follows the [single-tick cohort study](../2026-12-17-protected-cohort-schedule).
It places encoding on either side of one constrained operand link.
The wide reference reserves separate feed and issue deadlines for two
K128 BF16 halves. A narrow K256 issue can use a packed INT8 block.
The model charges 512 B for the wide pair and 260 B for the packed
operand with its scale header. Aligned cases charge whole bus beats.
The sideband case sends a 256 B data block and charges the 4 B header
separately. The replay keeps the same model clock and wide deadlines in
each comparison. Bounds and admissions for GEMM come from the captured
ConvNeXt V2 guard. The convolution cases reuse actual bank-feeder
release spacings, with controlled report delays and outcome masks.

## Causal link and fallback policies

The allocator reserves the latest feasible positions for each required
fragment, within its release-to-deadline window. Speculation can use
slots left unoccupied by those reservations. After learning the
outcome, the policy adopts an early packed candidate only if its
remaining link work and all other required operands still fit.
Post-link encoding advances any necessary wide transfers only if the
same feasibility check allows it. Transfer counts include partial
packed messages that are later discarded and any wide bytes already
sent for an adopted operand. Earlier delivery can reclaim a matrix
issue in the replay without moving a guard earlier than its declared
arrival.

For the 192 learned deadline profiles, packing after the report and
before the link saves payload traffic in 111 cases and modeled matrix
ticks in 65. Encoding after the link saves matrix ticks in 60 without
reducing the wide payload. Eager speculation admits the same number
of operands as waiting in this default grid, and exceeds all-wide
traffic in 36 profiles.

With additional guard delay, speculation admits at least one more
operand than waiting in 26 of 384 learned-pressure profiles. The
cutoff policy exceeds all-wide bytes in 11 profiles, versus 61 for
eager transfer. A one-operand witness shows the difference directly.
When the report arrives late, waiting cannot deliver the packed operand
before the first wide issue. The cutoff policy speculates on a single
128 B beat and finishes packing only on an accepting report. On rejection
it sends 640 B including the wide fallback, versus 772 B for eager
packing and 512 B for the wide baseline. All three keep the original
fallback deadlines in that witness.

## Exact refinement of a packed prefix

A common prefix can be kept for both paths if it has an exact
reconstruction suffix. For a fixed power-of-two scale the fallback
needs to identify which finite BF16 bit pattern mapped to the observed
INT8 code. The required fixed extension width for a cell of size
\(n\) is \(\lceil\log_2 n\rceil\). At unit scale the zero cell contains
32,258 patterns and requires 15 bits; at some tested scales it requires
16. Therefore a universal eight-bit fallback suffix per eight-bit
code cannot preserve the raw BF16 pattern. Nonzero cells have at most
191 patterns for the tested scales, and their rank is computed from a
small table indexed by the code. The zero cell keeps a literal wide
word. The implementation checks exact round trips including signed
zero and subnormals on the tested finite domains.

For all 48 learned 256-value blocks, the 260 B prefix plus the actual
suffix reconstructs the original BF16 bits and takes 410–489 B,
compared with 512 B wide. With independent byte alignment for the two
half suffixes it takes 410–490 B. This is a result for the captured
blocks. The conditional codec does not impose that size limit on all
inputs.

The full-prefix protocol reserves its entire packed prefix and the
first reconstruction suffix by the first wide deadline. The split
variant sends independent half-code prefixes and reserves each with
its own suffix deadline. On acceptance it cancels both unstarted
suffixes and tightens the second packed-half reservation to the first
issue. The scheduler retains the wide fallback whenever this
tightening is infeasible.

| Extension protocol on 384 learned-pressure profiles | Profiles with lower payload | Profiles with earlier matrix finish |
| --- | ---: | ---: |
| Whole packed prefix | 192 | 144 |
| Split packed prefix | 336 | 187 |

The split policy finishes earlier in 43 of the one-tick profiles.
One 128 B/tick, one-tick-issue case reduces the matrix finish from
97 to 95 and moves 11,502 B including metadata instead of 12,288 B.
One reserved candidate rejects in this case and reconstructs its
wide operand exactly. The whole-prefix variant cannot reserve a
refinement there. Across the wider grid, the split protocol increases
occupied beats in 36 profiles even though it cuts payload bytes.
The scheduling model uses known suffix-length bounds, fixed cast
latency and zero additional decoder latency. Measuring the capacity
and service of a physical codec remains a separate experiment.

## Transfer across convolution lowerings

The 960 transport controls use eight consecutive prepared operands
from both the implicit im2col and Winograd bank-feeder traces.
They do not measure full convolution accuracy or finish time.
With prepared arrivals, the tested before-link policies adopt
packed operands in 120 im2col segments and zero Winograd segments.
When the same segments are made resident at the link, each lowering
has 120 segments with adoption. The different release clocks
therefore matter even with the same packet format and imposed guard
rules. Under these controls cutoff and eager speculation each admit
more operands than waiting in 150 of the 960 segments.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49976276709)
at `snapshot/operand-link-reservation-v11-20261217` verified 320
link cases, 2,916 schedule feasibility checks, 42 full-extension
reservation controls and two split controls. It checked all
48 learned block and 96 half-block reconstructions. The manifest
binds 52 source and input blobs and retains all eleven run logs.
Eight successful snapshots agree on overlapping fields. Three earlier
snapshots stopped at an erroneous witness assertion or a missing
test import and were corrected. The results describe payloads, modeled
latency and declared reservations. They do not measure silicon energy.
