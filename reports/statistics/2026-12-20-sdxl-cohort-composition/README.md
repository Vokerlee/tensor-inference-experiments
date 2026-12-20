# Does an early SDXL cohort help the next consumer?

The [row-cohort comparison](../2026-12-20-sdxl-row-cohort/README.md)
stopped at the residual store. This replay asks whether the early
result still helps when an actual operation reads it, including
competition for the resources that produced it. It reuses the
BF16 reduction order and Conv1/Conv2 dependencies of that tail.
The two consumers are controlled successors of this tile. They
are not asserted to be the native SDXL continuation.

## Predictions and controls

For each placement and dispatch priority, first reproduce the
complete archived schedule including its completion digest.
Append one of two same-width residual readers. The first is a
pointwise vector activation on 256 channels. The second is a
256-to-128 BF16 projection with a fixed pair of K128 steps and
FP32 accumulation. Apply either reader to all eight 128-row
stripes. Use the same input and output precision in all routes
within each consumer. This is a dependency and port replay
under a prescribed arithmetic contract.

- The vector reader can start on every stripe as its backing
  store finishes. One 64 KiB result slot contains its input and
  output successively. Charge the backing reread, the result
  staging and write, the activation and the backing store. The
  activation cost is four service ticks per 128-element packet.
- The matrix reader inserts its stripes between producer emit
  groups. Each uses the existing lowerer and shares its array
  context, weight traffic and service. Reserve 64 KiB of argument
  staging and 96 KiB of result staging for FP32 and packed data.
  Reload the same backing bytes and store each BF16 output
  before reusing its context and result storage.
- The deferred striped route performs exactly the same receiver work
  after the last source stripe. Both early and waiting source plans
  can use both striped receiver orders. Both reserve the same
  receiver memory, conservatively added to the source envelope
  even if their peaks would never overlap.
- The matrix consumer also has a stronger deferred whole-tile
  route. It reuses the argument and result arenas after all
  source work completes. It reloads the full input tile before
  issuing, then moves through K so each RHS block is loaded once
  for the whole tile. This reduces 16 RHS loads to two without
  changing the per-row reduction. The arena envelope is the
  larger of the two serial stages. Consider this route for both
  early and waiting source plans.

The replay compares these plans under the prescribed capacity
and port partition. It does not derive the minimum footprint
over all dynamic allocations, or forward data directly without
backing transfers.

A shorter source-only schedule can be less useful if it advances
rows while supporting fewer overlapped receiver operations, or
if the earlier receiver competes with the producer. A vector
result follows its true input stripe. The matrix reader may
have to wait for the full current producer emit group to hand
over the array safely. Thus first source, first receiver and
last receiver are distinct deadlines.

For each of four DMA/capacity profiles and each receiver, choose
the best source-waiting plan by receiver completion time from
both receiver orders and all archived priorities and placements.
Break ties by first receiver, first source, and producer
statistics. Compare early source plans against that control,
requiring that all three earlier deadlines be preserved.
Report total completion, visible first result and effective
reservation separately. This tests static joint selection at
matched resources and arithmetic. It does not measure native GPU
or accelerator time.

## Results

The eight hosted replays considered 950 placements and receiver
orders. The static region budgets admit 882. Each admitted
route was scheduled with three dispatch priorities. All parent
calendars reproduced the archived summaries.

Times are modeled ticks. The early route is the fastest early
alternative that preserves the control's producer statistics
deadline, first source stripe and first receiver output.

| DMA B/tick | RES | Receiver | Waiting first / final | Early first / final | Final advance |
|---:|---:|---|---:|---:|---:|
| 32 | 2 MiB | Vector | 710,328 / 752,824 | 699,328 / 741,824 | 11,000 |
| 32 | 2 MiB | Matrix | 748,600 / 755,768 | 737,600 / 744,768 | 11,000 |
| 128 | 2 MiB | Vector | 563,016 / 581,320 | 545,864 / 564,168 | 17,152 |
| 128 | 2 MiB | Matrix | 581,192 / 585,544 | 564,040 / 568,392 | 17,152 |
| 128 | 1 MiB | Vector | 488,345 / 589,721 | 446,770 / 594,482 | −4,761 |
| 128 | 1 MiB | Matrix | 592,797 / 597,149 | 447,026 / 606,258 | −9,109 |
| 256 | 1 MiB | Vector | 465,728 / 564,292 | 458,312 / 556,872 | 7,420 |
| 256 | 1 MiB | Matrix | 567,876 / 569,796 | 560,456 / 562,376 | 7,420 |

All fastest waiting matrix controls select the deferred whole
tile. For the three positive profiles the early matrix plan
does the same. In those cases the receiver tail is unchanged
between the selected waiting and early source schedules.
The gain comes from finishing the source sooner while
preserving the preceding statistics deadline. A streaming
matrix receiver is unnecessary for that throughput gain.
The vector reader starts on the first stripe, and retains the
same shift at both ends. Each positive comparison has an equal
result-region peak between its early and waiting route.

At 128 B/tick and 1 MiB, the unconstrained 512-row checkpoint
would improve both completion times by 9,057 or 9,061 ticks,
but would delay the producer statistics by 240 ticks.
The deadline-preserving 256-row plan gives a useful first
result sooner at the cost of later completion. Against the
fastest waiting matrix plan subject to being at least as fast
overall as the early route, compare first outputs at 488,217
and 447,026. If only first output matters, the waiting matrix
route can instead reach 439,174 with completion at 671,110.
The corresponding waiting vector route reaches 439,430 and
654,598. A first-output advantage over the throughput control
therefore does not establish an unconditional latency gain.

The schedule selects the checkpoint size and placement using
graph and resource information already known at compilation.
Its surviving gains justify keeping it as a static application
of the graph analysis. These results show no need for a new
streaming matrix interface for the tested throughput objective.
A candidate for such an interface needs a receiver that can
sustain its weight reuse across interleaving and preserve a
binding earlier deadline.

## Reproduction

The [eight hosted jobs](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50655498050)
used Python 3.12.16 and
[snapshot/sdxl-cohort-composition-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/729f4492e24125dc21a66b027532239839324f5e).
The [replay ledger](result.json.gz) contains all feasible and
excluded routes, preserved deadlines, receiver arrivals, service
counts and reserve sizes. Repeat for both receivers at 32/2,
128/1, 128/2 and 256/1.

```sh
python3 scripts/check_sdxl_cohort_composition.py --dma 128 --cap-mib 1 --receiver matrix --output /tmp/composition.json
```
