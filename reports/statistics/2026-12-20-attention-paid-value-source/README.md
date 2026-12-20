# Pay the value producer before deciding what to keep

The [earlier exact release comparison](../2026-12-20-attention-shared-zero-release/README.md)
found a capacity gain if V was written at a forced external
cadence while QK ran. This replay makes the value producer part
of the matrix schedule. It asks whether an exact zero flag can
arrive while packed K/V is still producing values, and whether
splitting the projection changes the available action.

## Frozen cut

Use the recorded DINOv3 source width of 384, a 64-lane head
and the 1,029 keys from the six first-block heads at 512 pixels.
The four sampled query rows and the exact FP32 panel supports
come from the [reader-support replay](../2026-12-20-attention-rank-reader-retention/README.md).
The later block with a reader on every panel is a control.
These are sampled operations on one image, with the original
projected values used as the numerical reference. The calendar
uses a one-head lowering, including a projection of those four
Q rows, rather than a full multi-head or native hardware trace.

Assume one 128-column matrix array and a 64-element FP32
projection K-slice. One modeled issue traverses one K-slice of
an output row for four ticks. A packed K64/V64 pair shares that
issue. A separate K64 or V64 projection costs the same issue
with unused columns. A transition among projection, QK and P/V
costs eight ticks. Charge weight load, every required read of
X, projected K and V stores, two vector lane passes for Q/K
RoPE, K reads, full-row normalization, P reads and V reads.
K, V and backed storage share the local value port. Backing
service is 128 B/tick, conditional on also acquiring that
port. Ordinary argument and value service are 256 B/tick.
These are model prices. No fused or split kernel with identical
rounding is claimed to run natively.

Project all K and any packed V before the corresponding QK
block. Compare fixed interleaving and a complete projection
barrier. The static search enumerates the per-panel mixtures
of packed/local and late, and separately the mixtures of
packed/local and packed/backed, under three issue priorities.
A later V read from backing pays both the transfer and local
restore. Retain the union of nondominated finish, local K/V
peak, backing peak and backing traffic, with separate first
attention output and full-window deadlines.

The guarded controls freeze one all-packed or all-late
projection order and FIFO dispatch before seeing P. The flag
has one additional vector control tick after its normalized P
packet. The all-packed route may release and skip reads of
certified zero panels, but pays their production. The all-late
route can omit a zero panel's original V projection and its
subsequent read. Toggle each zero independently and verify the
same issued history before its own flag. Also add an independent
exact V reader after the first output. That reader needs every
original panel and prevents elimination of its projection.

The local K/V metric counts live projected K and V from the
start of the relevant write through the final physical read
or certified retirement and includes P/V accumulators. The
backing metric counts a parked record until its restore or
retirement. All compared modes retain the same 1,580,544 B
of immutable X. The record lists the common modeled weight
and maximum projection argument/result reservations separately.

## Results

The fastest tested fixed route is packed/local. It finishes
in 36,772 ticks and uses 295,936 B of local K/V state. The
guarded packed route issues its first flag at tick 35,391,
after the final packed V store at tick 35,292. The peak
therefore stays at the packed reservation plus two bytes of
bitmap. Skipping zero reads and products still saves 683–1,182
ticks on the six first-block heads. The all-nonzero control
pays one extra tick and retains every panel.

The fixed frontier contains 25 nondominated schedules. Moving
some exact V to backing or projecting it late reduces local
K/V under the same output contract, at respectively higher
backing use or higher time. At a local K/V limit of 33,794 B
with no backing, its fastest plan is all-late at 68,008 ticks.
The guarded all-late plan uses **33,794 B and 38,824–51,251
ticks** on the six zero-support cases. It projects 128–512
of the 1,029 value rows. The comparison uses the same limit
and the same original projected value for every surviving read.
Static routes that deliver by those particular guarded deadlines
require 165,120–295,936 B without backing. The guarded
all-late route is still slower than unconstrained packed/local.

Adding the exact sibling forces all 1,029 original V rows to
be produced. The guarded all-late peak returns to 264,450 B,
with full completion in 67,777–68,305 ticks on the six heads.
The first attention calculation still omits zero contributions,
but this no longer removes the sibling's computation or
retention obligation. The capacity case therefore requires
a complete reader set, not just a zero observed by one
consumer. Timely disclosure cannot eliminate work already
committed by the packed producer. It can eliminate a
split producer that has no remaining reader.

A measured model-level application would need all active
queries and other V consumers over independent inputs, as
well as a verified projection mapping and service prices.
The sampled calendar establishes the conditional ranking
and a concrete source-level counterexample to assuming that
an externally paced V stream is available.

## Reproduction

[Hosted replay 50691352600](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50691352600)
produced [result.json](result.json) using Python 3.12.16.
The result records the geometry and archive hashes, the static frontier
and both reader contracts.

```sh
python3 scripts/check_attention_paid_value_source.py --output /tmp/result.json
```
