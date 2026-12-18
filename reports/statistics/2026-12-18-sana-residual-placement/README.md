# Placement and causal credit at a finite SANA residual join

The comparison uses the [same 896 captured projection rows](../2026-12-18-sana-finite-skip)
in 56 SANA-Sprint calls. Projection, paired skip, and timestep gate are
read as BF16. The reference explicitly rounds the gate product and
the skip addition to BF16. The archive is from the post-GLUMBConv
projection. The internal SiLU/value product is outside this cut.

The projection starts at producer P and a consumer C needs the completed
residual. The carrier may cross the interface before the gate, after
the rounded product, or after the entire residual. All compared coded
paths use the same INT4, INT8 and E4M3 panel carriers with exact BF16
fallback. The receiver's output has the same BF16 representation
and is compared with the same wide reference. The gate vector is a
common resident input at both sites. There is one consumer of the raw
projection in this comparison.

## Skip placement changes the byte comparison

A skip panel has one initial copy at P or C, or a copy at both in the
replicated control. With one copy, moving the addition away from
that copy requires an extra 256 B skip-panel transfer. Committing to
a cut before the gate or after the rounded product keeps the
addition at C. The post-residual cut places it at P. The local
policy puts the addition at the single skip's home on each panel.
The two-copy control accounts for live copies used by the schedule,
leaving their initial population cost outside the comparison.

Remote skip probes for the pre-gate and product cuts carry six bytes
of norm and peak information per panel. The early reference lower
bound uses the rounded true gate product. The numerator uses the
shared norm-constrained rounding bound. If skip is local to P,
the first two cuts can evaluate the exact reference and candidate
finite residual at P. The post-residual option codes the exact
finite reference at P, then rounds the reconstruction to BF16.
All policies charge against cumulative lower credit at each panel.

| Initial skip placement | Pre-gate | Rounded product | Post-residual | Local join | Raw local join |
| --- | ---: | ---: | ---: | ---: | ---: |
| Receiver only | 2,039.95 | 2,048.90 | 4,094.86 | 2,039.95 | 2,304 |
| Producer only | 3,626.37 | 3,677.12 | 1,790.86 | 1,790.86 | 2,304 |
| First three panels at producer | 2,559.88 | 2,593.30 | 3,326.86 | 2,005.28 | 2,304 |
| Interleaved copies | 2,653.63 | 2,715.97 | 3,070.86 | 1,887.88 | 2,304 |
| Replicated | 1,322.37 | 1,373.12 | 1,790.86 | 1,790.86 | 2,304 |

Values are mean bytes per row at \(1/256\), including auxiliary
messages and both link directions. "Interleaved" has one copy
per panel, alternating its owner. On the first sampled row of
each capture call, an offline byte-minimizing frontier can pick
a different cut and format on each panel. Its state retains
transported bytes and unspent credit, eliminating states
dominated on both. At interleaved ownership it gives 1,916.61 B
versus 1,941.32 B for the local greedy policy on those same
56 rows. This optimum is restricted to the declared byte menu
and valid ordered credit. It neither models time nor supplies
an online policy.

## Service can reverse a payload ranking

A modeled full-duplex link has a fixed bandwidth in each
direction. Matrix panels arrive every four ticks. The full skip
has a declared release delay relative to each panel. A producer
vector server executes the declared observer and encoder work,
then forward transport delivers the payload. Consumer service
includes decoding and any remaining vector operations.
Projection and payload reservations, pending incoming carriers,
and skip lifetimes at both sites are tracked separately.
Raw projection, raw rounded product, raw post-residual and raw
local placement compete in the control menu.

At \(1/256\), 64 vector lanes/tick, 32 B/tick, the light modeled
producer cost and a three-panel skip delay, receiver-owned
skip gives mean completion 76.11 ticks for the pre-gate cut
and 73.85 for the product cut, versus 76 for the quickest raw
control. Over a 16-row fixed-order stream the pre-gate cut
averages 1,042.04 ticks and the product cut 1,043.25, against
1,156 for the raw control. In the interleaved single-copy case,
the local join saves bytes yet averages 84.64 ticks on an
isolated row against 76 raw. At the 16-row stream it averages
1,029.89 against 1,156. Sender-side compute, warm queue state,
and receiver wait can reorder the policies. Captured rows are
noncontiguous. Concatenation is a service scenario with an
explicit load order, not a measured continuous neural execution.

## Receiver feedback without relocating skip

With receiver-owned skip and a pre-gate carrier, an exact BF16
message lets C evaluate the finite wide residual. A receiver norm
tap can send a four-byte lower bound on squared energy. For a coded
message, the completed candidate's reported norm can also give
credit: subtract the upper error radius from the lower norm and
square the nonnegative remainder. The sender already has the
candidate's finite error bound and need not send it back to C.
At most the increase over the early reference credit for that
panel can be used, and only after the actual acknowledgement
time. These are adaptive runtime decisions on archived values,
with no per-layer calibration.

The feedback submodel reserves one 16 B/tick descriptor slot
for each upstream norm/peak message, and each eligible feedback
message pays a later slot and one downstream norm pass. The
raw-only policy reports after exact messages. The all-message
policy also reports after coded messages. Both pay for every
message they request, including ones whose credit does not
increase the bound or arrives too late. Forcing the first one
or three panels to use the exact carrier is evaluated separately.
The feedback model uses a dedicated metadata path and a serialized
observer/packer, so its completion times are conditional on this
submodel.

| Feedback policy | Mean bytes per row | Mean modeled completion tick | Positive updates usable per row |
| --- | ---: | ---: | ---: |
| No returned credit | 2,039.95 | 76.98 | 0.00 |
| After exact BF16 messages | 1,968.78 | 76.49 | 4.21 |
| After every message | 1,976.95 | 76.48 | 5.83 |

The table uses \(1/256\), a three-panel skip delay, 64 lanes/tick,
32 B/tick, and three observer passes per panel. Bytes include
both kinds of metadata. The raw-only policy saves bytes in 554
rows and finishes earlier in 296 relative to no returned credit.
The all-message policy uses more net bytes on average than the
raw-only policy despite receiving more usable credit events.
Both deliberate raw seeds match the raw-only policy for this
profile. With six observer passes an otherwise matching raw-only
profile saves bytes but finishes 1.27 ticks later on average
than the no-feedback version. Feedback policy and its timing
must be compared at the same completed output boundary.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50207977877)
checks 1,663 service, allocation and rounding controls before
replaying the native rows. It evaluates 120 isolated-row
service profiles, 30 sixteen-row profiles, and 72 feedback
configurations with five policies each. The three successful
hosted runs agree exactly on the complete placement profiles
and row decisions. The first two attempts exposed an omitted
two-copy case in the storage ledger, and the fifth a missing
feedback helper import. The [archive](index.json) binds all
six logs and 72 source and capture objects. The service model
does not measure device timing, energy, or end-to-end image
quality.
