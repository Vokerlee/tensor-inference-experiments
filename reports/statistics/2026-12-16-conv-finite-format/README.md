# Finite-precision hardware paths for convolution

Exact convolution on matched spatial inputs is the common reference. Each
case uses two horizontally adjacent captured SANA or LTX patches, synthetic
positive or signed filters, and four active output lanes in a modeled N128
return. The arithmetic audit tracks four signed contributions at the same
spatial coordinates. They come from input transform rounding, integer
packing, matrix partial-return rounding and inverse rounding. Their sum
reconstructs the measured discrepancy exactly. The replay also evaluates the
same discrepancy after ReLU and after a horizontal contrast.

## Arithmetic and resource contract

- im2col gathers original BF16 operands, or packs them to signed INT8 or INT4
  using one covering power-of-two scale per packet.
- Winograd F(2,3) uses BF16 after an exact small input transform or rounds
  both separable stages to BF16. The exact-transform variant models a fused
  arithmetic boundary and requires adequate internal precision. The other
  high-precision route rounds the separable input stages to FP32, splits each
  prepared operand into three exact BF16 significand slices when representable,
  and issues all slices. Integer modes round either the fused BF16 or the
  two-stage FP32 preparation to the same INT8/INT4 packet contract. Synthetic
  transformed filter coefficients are exact under the common scaling.
- Matrix subissues use exact local products and sums with a specified FP32
  rounding of the running accumulation at each partial return. Both axes
  of the Winograd inverse round to FP32. These rounding boundaries define
  the model and need not match a native reduction tree.
- The timing replay puts 128 BF16 or 256 integer lanes through an issue and
  charges one FP32 N128 return each time. INT4 uses the same K256 issue as
  INT8 with a smaller resident payload. The three-slice route pays six issues
  for 256 values and holds its slices until issue. Both routes use the prior
  bank/overwrite model, common prepared/source bytes and an output service
  port. The replay searches fixed preparation gaps of two, four or six ticks
  under the same bank contract. It uses the witnessed source-read placement
  at each launch. Other dynamic schedules and streamed fallback can change
  capacity and finish time. Frontend transform latency is swept from four to
  eight ticks for Winograd with the same modeled throughput. The integer
  scale occupies one local word and adds one preparation tick.

## Output accuracy and admission

For each candidate packet, sum the positive and negative activation residuals
against the exact prepared values. These two sums and precomputed weight
extrema enclose the signed receiving error per output. A packet fragment's
operand L1 norm and the compiled maximum absolute weight bound the partial
dot magnitude. Propagate its FP32 rounding radius through each accumulation
and inverse stage. The resulting bound is computed from prepared operands
without the realized matrix product. The hosted audit checks it against the
realized arithmetic. The tolerance is supplied from the common spatial
reference amplitude with a one-unit floor. It is an experimental control.
The fixed-mode calendar does not time the certificate or producing several
candidate operands for a runtime decision.

The hosted control includes a pair of finite rounding modes for which every
coordinate is closer under the finer mode, but a signed contrast is farther
from the reference. Thus a per-coordinate precision order alone cannot
prune a route for arbitrary later vector operations.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49892484827)
checked 511 independent enumerated rounding cases, the contrast control,
20 captured tile/filter pairs in 10 two-tile cohorts, 32 shared
hardware/latency profiles, and 5,120 matched cohort/tolerance/capacity cases.
The following table selects the earliest route among modes that satisfy the
specified relative tolerance with their realized error and fit the witnessed
calendar. Both routes have a feasible mode in every 16 KiB case.

| Relative tolerance | Winograd earlier | im2col earlier |
| --- | ---: | ---: |
| 1/64 | 320 | 0 |
| 1/256 | 288 | 32 |
| 1/1024 | 128 | 192 |
| 1/4096 | 0 | 320 |

The 32 and 64 KiB budgets give the same rankings. At 1/4096,
the fused and two-stage BF16 Winograd modes each pass 2 of 20 tiles, while
im2col BF16 and three-slice Winograd pass 20 of 20. The full three-slice
Winograd path retains 33,792 bytes at a two-tick preparation gap. A six-tick
gap keeps it between 7,680 and 9,472 bytes across these modeled profiles.
It remains slower than im2col at 1/4096 with 16 KiB or more after searching
all three gaps. At 8 KiB and 1/4096, im2col is the sole feasible route in
160 cases and earlier in 80, while neither fits the witnessed schedules in 80.

At 16 KiB, the pre-multiplication bound certifies the fastest mode in 160 of
320 cases at 1/64 and 160 at 1/256. At 1/1024 it selects im2col throughout,
although the realized-error comparison favors Winograd in 128 cases. This
quantifies the opportunity lost by using a sound but coarse bound. Any
benefit of a more expressive observation must be weighed against its own
service and retention costs.

Increasing Winograd input transform precision before INT8 increases the
final spatial discrepancy in 10 of 20 tile/filter pairs and decreases it in
10. On the first positive-filter SANA/16 tile, relative discrepancy changes
from approximately 0.324% to 0.525%. These paths use the same integer packer
policy, with its covering scale computed on each path's own prepared values.
The acceptance counts for the spatial, ReLU and contrast receivers are
available separately in the archived per-tile records. They can differ under
the common reference amplitude and absolute error budget.

The [archive index](index.json) binds the frozen sources, complete final
capsule and log for each hosted version. Version one used the fixed two-tick
preparation witness. Version two added the pre-multiplication enclosure.
The final version retains the same numerical cases and adds alternative
preparation cadences and the 64 KiB capacity. Modeled latency reflects the
specified queues, transfers and arithmetic service. The study has no target
hardware measurement of transform throughput, physical timing, energy,
or whole-network quality.
