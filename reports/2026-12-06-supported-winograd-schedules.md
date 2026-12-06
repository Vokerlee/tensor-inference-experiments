# Known support preserves source-capacity gains but weakens column retention

A stronger same-support comparison retains the source-capacity benefit for some
large convolutions. Retaining first-stage INT16 columns often sacrifices that
benefit by displacing weights or shrinking spatial cohorts. Neither an encoded
source nor a retained transform is uniformly preferable. These are conditional
memory/action results, not measured physical energy or a new numerical policy.

The subsequent [virtual-source control](2026-12-06-virtual-nearest-source.md)
removes the programming-count advantage for the five nearest2 operators.
The table here retains its explicit expanded-source ownership assumption.

## Comparable contracts and validation

The earlier [raw](2026-12-06-joint-raw-schedules.md) and
[producer](2026-12-06-joint-producer-winograd.md) shape-only schedules charged16
weight planes even for the five nearest-upsample convolutions with established
9/16 support. The new binder checks archived operator masks, pinned checkpoint
hashes, the support recognizer and producer quantizer sources, identical source
fingerprints and actual zero-coordinate hashes in both representations. It
verifies54,656 frozen producer zero rows. The24 operators have nine semantic
contracts across eight shapes; identical shapes can require different masks.

The2016 profiles cover four frontends, both source/loop orders, three weight
layouts, two im2col placements, producer padding alternatives and eager versus
conditional zero-eliding preparation. An independent auditor checks all13,932
frontier points and70,501,968 chronological weight references. Twenty-five core
tests include dense legacy projections, capacity pressure and corrupted counts.
[Complete evidence and commands](statistics/2026-12-06-supported-winograd-schedules/README.md)
preserve every point; no new model is loaded.

Both arguments share2MiB ARG, and the receiving state shares2MiB RES. A producer
column costs8*M*K bytes and replaces the old scratch with2*K bytes, while all
source, headers, masks, scales, control, weights and result buffers remain paid.
Known inactive planes avoid weight fetch/programming and array products, but
all16 coordinate retirements and FP32 inverse operations remain. Zero synthesis
payload is a subset of total retirement bytes, not an extra compulsory copy.
The two-byte mask fits within the existing4096-byte control reservation.

## Where compact source still helps

Examples use retained source, cohort-first order, padded weights, MRU, im2col
outside ARG and pixel128 producer padding. Select minimum programming contexts,
then source reads, then backing weight bytes. These are not energy optima.
`A` is the active transform-plane count. Every context action is a prepared
weight programming event, not an individual product or a clock cycle.

| H×W, C→O | A | Raw stream contexts | Producer stream contexts | Producer column contexts |
|---|---:|---:|---:|---:|
|32×32,32→1024|16|128|128|128|
|64×64,1024→1024|9|1728|864|1152|
|128×128,1024→512|9|2880|1440|2160|
|256×256,512→512,upsample|9|2808|1800|2736|
|256×256,512→512,ordinary|16|4992|3200|4864|
|512×512,512→256|9|5472|3600|5184|
|512×512,256→256|16|3200|3200|3328|
|1024×1024,256→128|9|3591|3591|3744|
|1024×1024,128→128|16|6384|6384|6384|

The former dense context counts remain useful historical controls; they must not
replace the supported operator counts above. At1024px C256, raw streaming already
retains all nine weight banks and needs only nine backing fetches. Compact source
cannot reduce context count there. At512px C256, raw stream fetches1562 times
under this selection; producer stream retains all32 banks and fetches32 times.
The raw frontier also offers32 fetches with more programming actions. Therefore
1562 is not an unavoidable raw cost.

C32 remains unfavorable with pixel128 padding:133,120 producer source-read bytes
versus65,536 compact BF16 bytes. Compact-live producer storage is another modeled
variant requiring its own writer/address contract. Fused encoded arrival and a
separate BF16-read/encode/write prepass remain distinct; neither whole-source
residency nor64MiB graph lifetime is implied by these local fits.

## Why fewer transforms can cost more

[Actual column replay](2026-12-06-producer-column-stream.md) already established
exact equality with producer streaming. This sweep adds the paid shared-memory
comparison. At512px C256, the selected producer column has only one cache slot
and3328 backing fetches, versus32 slots/32 fetches for streaming. A column plan
with32 fetches exists, but needs215 cohorts versus100 for streaming, hence6880
versus3200 programming actions. At1024px C256, a nine-fetch column plan needs480
cohorts versus399 for streaming. Retention does not make reloads unavoidable;
it changes the available tradeoff.

Per window/channel/output-panel visit, eager integer streaming performs48 adds
and64 source-code uses. Eager columns perform32 adds and32 source uses, plus32
intermediate-write bytes and64 intermediate-read bytes. Known9/16 support permits
a conditional pruned stream with27 adds/36 source uses, versus21 adds/24 source
uses and24 write/36 read bytes for columns. These are generic dead-coordinate
elisions; further producer-identity specialization is not credited.

Thus the dense column saves32 one-byte source uses for96 retained bytes; the
supported column saves12 source uses for60 retained bytes. With equal byte-action
prices, the source/intermediate inventory grows rather than shrinks. Source and
intermediate actions can have different physical costs, so no energy verdict
follows from byte sums alone. The conditional pruned frontend has not been newly
executed numerically; the earlier exact eager column replay remains its boundary.

## Interpretation and next gate

Keep representation, support, retention and placement as independent choices.
Known support is established, and column reuse is established in
[Andri2022](https://arxiv.org/abs/2209.12982); neither is a new PhD claim.
The useful surviving lead is the interaction of a live encoded source with
finite weight/result residency and exact receiving reconstruction. Its total
benefit still competes with quantizer/metadata work, possible second digit
products, fixed FP32 output traffic, inverse work and source lifetime.

Raw post-transform8 and producer pre-transformPOT8 change the numerical contract;
exact producer stream/column equivalence does not establish original-network
quality. Before a hardware-benefit claim, test the composed producer policy in
subsequent network layers with a fresh matched reference, and price the surviving
schedules under explicit component costs. No host duration is used as target
latency. Shape-only savings, ideal overlap and unpriced cache capacity cannot
substitute for either gate.
