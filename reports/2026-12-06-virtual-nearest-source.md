# Virtual nearest sources remove an apparent precision/residency advantage

When both raw BF16 and encoded sources retain pre-resize values, their streaming
frontends achieve equal minimum matrix-programming counts in all120 matched
policy pairs for the five nearest2 convolutions. The earlier capacity advantage
under expanded-source ownership is therefore not a quantization-specific benefit
for these operators. Ordinary convolutions remain a separate, surviving scope.

## Stronger source control

The [supported comparison](2026-12-06-supported-winograd-schedules.md) already
gives both representations the known nine active F2 coordinates. It still stores
the source after nearest2 replication. The new control keeps the original
H/2×W/2×C source and maps valid expanded coordinates `(y,x)` to `(y>>1,x>>1)`;
padding supplies zero. No folded weights or different matrix arithmetic is used.
Per-pixel128 quantization preserves replicas under the existing source contract.
Other spatial groups, origins or feedback need their own commutation proof.

Small integer source/code/exponent window tests preserve every source value,
metadata tag and transformed output, including boundaries. This is a numerical
address witness, not new complete-network inference. Generic replication removal
and prepared resize-convolution folding are established in
[Colbert2021](https://arxiv.org/abs/2107.07647) and
[Colbert2023,Section6.4.2](https://escholarship.org/content/qt21q014c9/qt21q014c9.pdf).
The latter folds weights; it does not supply this virtual Winograd bank protocol.

The inventory changes source ownership only. Both inputs/metadata still share
2MiB ARG; receiving state shares2MiB RES. Mapping state uses64 bytes inside the
existing4096-byte control reservation. We do not reduce generic pruned frontend
work, source value uses, metadata examinations, all16 inverse retirements, weight
preparation or result payloads. Quartered whole-source payload is not a quartered
physical service/energy measurement. Writer routing and finite-bank delivery
remain conditional requirements.

## Counts after the stronger control

Select retained source, cohort-first order, padded weights, MRU, line reserve0
and pixel128 producer padding. Minimize programming contexts, then source reads,
then backing weight bytes. These selections do not optimize physical energy.

| H×W,C→O | Expanded raw / producer contexts | Virtual raw / producer contexts | Virtual raw / producer backing fetches |
|---|---:|---:|---:|
|64×64,1024→1024|1728 /864|576 /576|547 /531|
|128×128,1024→512|2880 /1440|1008 /1008|918 /780|
|256×256,512→512|2808 /1800|1800 /1800|888 /600|
|512×512,512→256|5472 /3600|3600 /3600|36 /36|
|1024×1024,256→128|3591 /3591|3591 /3591|9 /9|

Equal minimum programming counts also hold across all120 matched streaming
pairs: five operators × two source orders × two loop orders × three weight
layouts × two im2col placements. Producer source reads remain narrower, and
some selected backing-fetch counts remain lower. Neither implies lower total
energy: producer alignment, possible second digit products and fixed FP32
returns remain. Some other points trade more programming for fewer fetches.

Producer columns still lose weight residency in important cases. At512px C512,
the selected virtual source stream retains all36 banks and fetches36 times;
columns retain eight banks and fetch2886 times, at the same3600 programming
contexts. Thus simply retaining transformed columns can undo a useful source
fusion. The full frontiers preserve alternatives rather than treating these
reloads as unavoidable.

## Evidence and implication

The [complete capsule](statistics/2026-12-06-virtual-nearest-schedules/README.md)
preserves720 profiles/2367 points and an independent audit of8,104,104 weight
references. Seventy-three affected tests pass. Unique-address sets and actual
physical layouts are checked before expanded shadows reuse earlier independent
oracles with explicitly nonphysical enlarged audit budgets. The auditor imports
no virtual candidate generator. Commands, logs and deterministic selections stay
available; no new model is downloaded.

This closes the proposed programming-count advantage for these nearest2
operators within the declared policy family, rather than closing every possible
hardware benefit. Lower source traffic, addressing/port costs and numerical
quality still need their own comparison. No virtual projection is legal for the
six ordinary256px C512→512 convolutions merely because their geometry matches.
Their expanded-source contexts remain4992 raw versus3200 producer under the
same selection. The512px C256 ordinary stream also retains its backing-cache
tradeoff. Focus the next numerical gate on surviving operator classes; do not
use nearest-source duplication as evidence of new runtime precision adaptation.
