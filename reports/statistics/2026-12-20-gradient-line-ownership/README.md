# Whole-line retention between forward FC2 and its weight gradient

The [streamed gradient comparison](../2026-12-20-gradient-streamed-landing/README.md)
fits a lossless gradient operand in 58,584 B using 32 B transactions.
The [Wan and SANA layout comparison](../2026-12-20-feedback-slot-addressing/README.md)
found that a whole-line port could retain values packed at a finer
granularity. This replay transfers the ownership rule to a different
dependency. The forward product reads each original BF16 packet before
the encoder consumes it. The weight-gradient product reads its exact
reconstruction after the forward cut.

## Frozen rule and controls

One packet consists of two rows of 128 features. In the first replay,
the producer and the gradient visit packets in K-major order. A whole
K128 feature panel owns one stream and flushes its last line before the
next panel begins. Each intermediate append flushes only full lines.
The remaining bytes stay in one assembly tail. These lines require no
preservation reads. The late reader visits the same records and keeps
a read-ahead suffix. Compare 32, 256 and 512 B transactions on a fixed
32 B/tick activation port. Retain the previous argument, matrix and
result costs. The arena pays for original ingress slots, the retained
payload, its directory, the directory staging and codec scratch.
Positions and lengths follow the same exponent codec and exact BF16
escape as in the original experiment. Every record is decoded in the
audit. There is no gradient approximation or changed output contract.

The fixed compiler menu also varies the issue order, ingress slots and
slab size. It includes row-major and K-major execution, one and two
ingress slots and 8, 24 or 48 rows per slab. The reported static minimum
chooses the best of these plans per input using full knowledge of the
sizes. An interleaved layout is given fixed slab addresses and one tail
for each feature panel. The original compression path and the best
raw path to global backing at 4 B/tick provide separate controls. For
the original compression path the replay checks the complete archived
summary, including its schedule hash.

The follow-up lets both readers cross the panel boundary in one
monotone packed stream. The address counter is carried across panels,
and the gradient assembler keeps the already fetched suffix through
the intervening gradient issue. The base is fixed, the number of
packets is known and every packet contains its length. This variant
removes the per-panel directory and the intermediate end padding.
It needs K-major service on both sides. The model tests one additional
vector tick per encoded record and one per decoded record, alongside
a zero-tick control. The model grants forward BF16 and late decoding
scratch, checks each flush and read against its line size, and keeps
room for a boundary transaction in the explicit reservation.

## Results

The per-panel rule at 32 B uses 57,664–57,792 B and
10,972–10,979 ticks with two slots and the paid decoder. At 256
and 512 B it needs 59,392 and 61,952 B, respectively. Neither wider
transaction fits the arena anywhere in the per-slab menu.

The continuous stream with two slots fits at 256 B on every input,
including the held block. It reserves 58,112 B and takes 10,969–10,985
ticks. At 512 B, maintaining distinct tail and assembly storage puts
the double-buffered path at 58,880 B, 296 B over budget. The one-slot
path fits and takes 13,130–13,162 ticks. That is slower than the
12,268 ticks of raw backing at 4 B/tick.

Using the same 512 B line for the tail and the start of the next
assembly reduces the two-slot reservation to 58,368 B. Across all
ten inputs the maximum live assembly is 903 B, which fits two lines.
The schedule retains both ingress slots and completes in
10,977–11,009 ticks through the gradient result. The held block
takes 11,009. This is a fixed scheduling choice based on the
order of both readers. Exact cross-panel streaming saves capacity
by carrying a partially filled line across the panel boundary.
Reuse changes whether the double-buffered schedule fits while
leaving its transfer count and model time unchanged.

The remaining 216 B allows no extra 512 B raw copy in this arena.
The result assumes the original register-side codec and that the
existing assembly stage can keep a suffix across the gradient issue.
An uncompressed record and its two-byte header can exceed the
two-line reservation with a nearly full tail. The observed packets
never do. A general implementation needs a safe overflow path or
a stronger bound. Independent or reordered late readers would
require another comparison. The [direct local route](../2026-12-20-gradient-spill-transport/README.md)
can be faster when extra result SRAM and bidirectional addressing
are available.

## Reproduction

Run `python3 scripts/gradient_line_ownership.py --output /tmp/gradient-line-ownership.json`.
The [per-panel replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50585734565),
[continuous-stream replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50585881525)
and [shared assembly replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50586011434)
agree on the overlapping schedules. The final [result](result.json.gz)
was generated from `snapshot/gradient-line-ownership-20261220`.
The replays use nine cohorts from one archive and a second block with
a derived GRN activation. The gradient request is a controlled dense
fixture. The models do not measure native backward timing, final
training quality, energy, bank arbitration or a circuit implementation.
