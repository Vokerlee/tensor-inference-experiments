# Early correction trades waiting for holding state; source dependencies still apply

Source-early HIGH correction can overlap a matrix pipeline, but it does not
remove correction service or storage. The new projections retain ready HIGH
vectors, waiting LOW vectors, sparse packets and weight access separately.
They also drain each selected materialized layer before its successor source
becomes available. A no-backpressure profile with a small completion penalty
can still require more storage than the declared local arenas.

## Matched numerical source and timing assumptions

The saved S1/S2/S4/S8 row streams and their measured decoder quality are reused
without changing codes, weights, retirement order or arithmetic. No new neural
forward, prompt or model download is performed. The [preceding degree study](2026-12-07-refinement-service.md)
binds all row decisions, output arrays and quality limitations.

Each source row launches a serial sparse correction at its input arrival.
Its LOW result becomes available after a declared fixed latency. The two
results join and retire in original issue order. Waiting LOW includes rows
with no correction when an earlier row is unfinished; ready HIGH is held until
LOW arrives. Half-open holding intervals release state before same-time
allocation and avoid counting both representations of one joined row twice.

Array period 4, correction-step 2/4, LOW latency 0/256/1024 and context-gap 0/256
ticks are abstract parameters. They do not measure an actual systolic latency,
NPU clock or native INT8 mode. Unlimited holding and no backpressure expose
the state required by this nominal stream. These are not finite-buffer NPU
latencies, optimal loop schedules or energy estimates.

## Causal layer composition matters

The first 144 profiles concatenated all captured layer sources into one nominal
arrival stream. That is a diagnostic with preavailable sources, not a causal
neural schedule. Cool later work could hide unfinished earlier work. A unit
counterexample completes in 100 ticks under that assumption but requires 160
after enforcing its two materialized source dependencies.

The accepted 144 profiles therefore project six selected layers independently,
preserve their identities and sum their modeled costs. All 864 per-layer
projections remain available. Common neural work between interventions,
programming constraints beyond the declared gaps, and true fused inter-layer
streaming remain outside this composition. A different fusion schedule requires
its own dependency, halo and memory proof. The first profiles are retained with
this boundary; their global ratios are not substituted for the causal results.

## Executed early-join observations

The following rows use one sparse-vector step per array period, zero context
gap and LOW latency 256 ticks, equivalent to 64 declared array periods. Quality
is the already measured PSNR against the original BF16 decoder. Ratios compare
only the summed selected-operator projections with their matched ideal
pipelines; neither column is a complete-network hardware result.

| Policy | PSNR,dB,0 /1 | Conditional selected-operator ratio,0 /1 | Peak held-vector payload,B,0 /1 |
|---|---:|---:|---:|
|S1|58.01181 /50.93852|1.00000 /1.00000|15360 /17920|
|S2|58.38054 /51.09950|1.00000 /1.00000|21504 /24064|
|S4|58.91441 /51.37713|1.00804 /1.00000|3220992 /22528|
|S8|59.24447 /52.13687|1.91540 /1.68827|44626944 /42630144|

At S4/condition 0, the peak 3220992 B vector payload alone exceeds 2 MiB, despite
the small aggregate completion penalty. The largest affected operator is
`up_blocks.2.1.conv2`: its conditional ratio is 1.0473. Its memory requirement
cannot be inferred from the aggregate average correction count. At condition 1,
the corresponding S4 peak is 22528 B. A payload below the arena limit does not
prove a full fit because tags, scales, common inverse/output workspace and
other live state are additional.

Early work can also increase buffering. With S1/condition 0, zero LOW latency
holds at most one waiting vector. Latency256 eliminates LOW waiting but retains
up to 30 ready HIGH vectors; latency 1024 raises that count to 74. A hidden
correction delay is therefore not a proof of absent intermediate storage.

The aggressive S8 stream exceeds both local state budgets under several
declared protocols even with early dispatch. This rejects those protocols at
that nominal arrival rate. Backpressure, paid spilling, different service
widths or different schedules remain alternatives; it does not prove that S8
is impossible on the accelerator.

## Pin complete banks or copy only required rows

If correction reads its W rows later, old weight codes must remain accessible.
The full-bank protocol holds 32768 B codes plus 512 B scales per live/current
context. At the table's S4 point, peak inventories are 101 banks on condition0
and three on condition 1. S8 reaches 128. These may overlap an existing ARG
cache and must not be added as a second free cache.

The stronger alternative copies only the needed 128-byte W rows when their
source packets arrive, retaining each copied packet until correction completes.
Its S4 peak row payload is 813696/12416 B, versus 3361280/99840 B for complete
code/scale banks. It additionally writes and later reads 55877632/35653632 B
per condition, separately from the original correction weight reads. Common
W-scale lifetime, packet state, scratch alignment and transfer ports remain
additional; this protocol is not credited with free copying. Releasing copied
rows incrementally or sharing duplicates could change its storage and needs
another explicit schedule.

Input-port sharing can impose a different bound from vector arithmetic. If
the padded 256-byte LOW inputs and 128-byte correction-row reads share a
256-byte-per-period service, the read-only lower bound is
`1 + correction_steps / (2 * array_vectors)` relative to LOW input service.
For S4 it is 1.2775/1.1771, before copied-row scratch traffic and other work.
This is a conditional shared-port bound. Independent ports give a different
constraint; the actual bank mapping and overlap are not established here.

## Evidence and limits

The [capsule](statistics/2026-12-07-early-join/index.json) contains seven reports,
both source-timing protocols, per-layer results, all transform-plane degree
statistics, commands and test/resource logs. Previous source tensors and output
arrays are referenced through their existing evidence rather than copied.

Analytic interval peaks and completion match an independent tick-stepping
implementation on 216 random configurations. Explicit tests cover early-HIGH
holding, sustained overload, weighted intervals, paid row copying and causal
source composition. All 55 affected tests pass. Maximum accepted-projection RSS
is 82244 KiB under 1000 MiB/no-swap/two-CPU limits; host resource consumption is
separate from the modeled arenas.

Accepted source is public 8895f67e, with the original preavailable-source
diagnostic at public ed367288. Reproduce using `probe_refinement_early_join.py`
and the archived bound commands. No new quantization algorithm, physical
throughput, silicon energy or full-request quality claim follows from this
subsystem study.
