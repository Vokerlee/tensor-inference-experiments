# A static screen for a speculative matrix schedule

A compiler considering a guarded change can reject it before executing
any alternative schedule if the proposed certificate, observation,
reservation or refusal path violates its contract. Admission under
these requirements leaves a separate question. The guarded schedule
must improve on a fixed plan after the cost of the same observer,
layout and consumers is included. This test transfers those checks
between numerical admission in attention, exact address placement in
SDXL, and a projected operand representation across ConvNeXt GRN.

## Frozen controls

The [P/V replay](../2026-12-20-attention-runtime-certificate/README.md)
supplies an observation and capacity control. The shared observer
writes 150 B of state into a proposed 44 B reservation. It cannot
decide by tick 161 and does not receive all required value descriptors.
The [SDXL result-port credit](../2026-12-20-sdxl-reader-credit-delivery/README.md)
supplies a refusal control. A one-tick control can read a status bit
produced by the mandatory last reader. Losing that signal before the
fork forces the backing route, which already loses to the common
fixed schedule across these fixtures. This use of archived results
is a calibration of the conditions, with no second P/V or SDXL run.

For a new replay, freeze the **same INT8+INT8 recipe** on the first
ConvNeXt GRN row in each block. Block 0 supplies the earlier known
acceptance, and blocks 1 and 2 supply the existing refusals for that
recipe. Use the original 1/128 certificate, including the normalization
interval, original fallback BF16 data and aligned result-port charges.
Evaluate 36 configurations using root rates 2, 3 and 4, two switch
prices, port reservations of 0, 23 and 24 ticks, and caps of 49,152
and 49,408 B. The decision uses the graph and resource prices.
The numerical outcome is used by the execution trace only after the
candidate projection and certificate evaluation. A single block
capture supplies the archived numerical records. This is a new
calendar and an independent dependency relative to P/V and SDXL.

## Screen and replay

At the last FC1 source activation, the prefix norm is already ready.
The schedule gives the scalar a remaining window of
`ceil(16 / roots) + ceil(128 / roots) + 1` ticks. Relative to the
same source completion, a refusal can decide after the maximum of
operand preparation and the port carry-in, four matrix issues, the
context switch, the three output-port transfers and the certificate
evaluation. The three transfers are the projection read, projected
pair write and certificate read. Refusal skips the compact write.
It has already paid the switch that raw would pay. Accordingly the
difference at the exact output is predicted by the larger of the
root window and refusal-ready time, minus the root window and that
switch. The proposed arena reserves the full 63 source rows and the
temporary 1,024 B projected pair, totaling 49,408 B. These are prices
for the recorded issue order and the three-port data paths.

Test the prediction using the existing paid event replay, relaxing
its pre-root guard only for the forced first attempt. The original
normalization readiness controls all work after that first issue.
Measure both first output and full drain. If the screen rejects, take
the predetermined raw route. Compare separately with the best
deadline-compatible fixed recipe of each block, including exact
wide, each fixed compact format and paid full-menu search for one
or two rows. The retrospective best fixed recipe is a stronger
comparison than the chosen raw fallback. Its outcomes are not used
by the screen.

## Outcome

The two rejected blocks match every predicted refusal time at both
endpoints, including held root rates 3 and 4. In all 36 configurations
the proposed admission or predetermined fallback preserves the raw
deadlines. The screen excludes 32 configurations. Of these, 14 fail
the endpoint condition alone, four fail capacity alone and 14 fail
both. Only the two-root, 49,408 B profiles with 0 or 23 ticks of
carry-in survive, with either switch price.

At a free port, both accepted INT8+INT8 cases tie fixed BF16+INT8
at 4,219 ticks. The held refusals lose 16 ticks to BF16+INT8.
Therefore the free-port profiles are **safe against raw and
unattractive against the fixed control**. At the 23-tick reservation,
the accepted block saves 14 model ticks at both endpoints. The two
remaining blocks take their raw deadlines with the same recipe
and guard. At 24 ticks with the same root profile, the rejections would be one tick late.
The cutoff is determined by the output deadlines even though
the accepted projection can still be faster. The benefit in the
one accepting block is local and gives no workload prevalence.

The checks justify an exclusion pass for this menu. They leave the
best physical plan among feasible candidates to a separate comparison.
The phased experiments use archive-derived arithmetic certificates
and modeled resource prices. They do not measure throughput on an
accelerator or establish a universal admission theorem.

## Reproduction

[Hosted CPU run 50688461412](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50688461412)
produced the [record](result.json) with all predictions, both outcomes,
budget failures and fixed controls.

```sh
python3 scripts/check_graph_admission_transfer.py --output /tmp/result.json
```
