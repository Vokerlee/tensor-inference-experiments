# The storage and traffic cost of early precision observations

The [receiver certificate replay](../2026-12-17-receiver-certificate-frontier)
found an im2col case where a first-tile BF16 output could certify a
later INT8 suffix. Its side observer used values at the nominal
prepared-packet times. This replay accounts for the operands and
transport needed to make those values available. Both im2col and
Winograd keep the captured source values, matrix issue interface
and incumbent wide deadline. The numerical test adds reproducible
irregular positive and signed integer filters to the earlier synthetic
filter families. Each lowering still produces an identical exact
reference on a paired input.

## Physical alternatives

- **Stage both formats.** An early preparation produces the wide
  packet and optionally its compact copy on a one-tick speculative
  encoder. The wide data and compact copy are held until the
  actual choice or consumption. Two wide 256-byte writes per
  packet reserve their slots. A compact copy uses remaining slots
  and is eligible for selection only if the write completes by
  the decision. The model includes pending copies in the capacity.
  The observation either taps the ingress or reads the staged data.
  Dedicated and shared read variants charge two 256-byte beats per
  observed wide packet. A shared observer must fit in the residual
  calendar after reserving the feeder's baseline reads. Input
  residence lasts until both consumers have used the values.
- **Gather twice from the raw cache.** Read and summarize a preview
  operand, then discard it. Form the chosen representation when
  the matrix needs it. The wide fallback and compact schedule have
  a common predecision history. The replay expands both gathers
  into timed 64-byte cache-word reads and measures the maximum
  per-bank and aggregate demands under a common bank mapping. Raw
  words remain live through their last required read. A separate
  preview scratch capacity is combined conservatively with the
  raw/prepared peak. This route uses the original wide output as
  its numerical anchor and tests five preview phases.
- **Return an earlier spatial coordinate.** In the staged route,
  a dedicated output tap can deliver one site or all sites as
  available. It returns both BF16 issue outputs for each required
  packet at a rate of one 512-byte vector per tick. The site support
  follows the im2col reduction or the nonzero Winograd inverse
  coefficients. The receiver uses its unchanged summation order.
  This returns extra result vectors independently of the scheduled
  full tile. The replay charges the forwarded bytes and an explicit
  receiving latency. It does not measure output-tap energy or add
  its result storage to the input capacity limit.

For each fixed fallback calendar, greedy FIFO service fills the
earliest slots left by protected work. It returns the earliest
possible completion for each observation prefix. A 96-case exhaustive
control checks the shared-beat scheduler. The replay traces 206
configurations per lowering and checks the signed relative bounds
against finite numerical outcomes. Its fixed port and space
prices do not infer native throughput.

## Same im2col decision, two physical costs

For the positive LTX-128/9 sum readout at tolerance 1/32, both
routes can select the same 19 late INT8 packets at tick 145.
Both move 32,000 packed bytes through the array input, versus
36,864 for BF16, and reach a spatial result at tick 198 or 200 at
the two descriptor charges, versus 217.

| Observer placement | Peak input capacity in both branches | Additional traffic |
| --- | ---: | --- |
| Inline observation, early operands and two staged formats | 24,320 B | 4,864 B of speculative staging writes |
| Preview gather and late materialization | 11,072 B, including 1,024 B of scratch | 36,864 B of cache reads |

The staging route's early all-BF16 capacity is already 20,992 B.
A larger measured peak under early staging therefore includes the
feeder backlog as well as duplicate encodings. The 12 KiB route
fits by re-gathering. It needs two 64-byte cache reads per bank
and up to sixteen in aggregate per tick in each branch, versus
one per bank for the recorded main path alone. The extra traffic
is in the modeled local cache, rather than a new off-chip fetch.
The two routes preserve equivalent numerical decisions and charge
different interfaces.

Moving the staged observer from an ingress tap to a shared read
port with two 256-byte beats per tick moves its statistics from
tick 133 to 206. All eligible im2col issues have then committed.
A three-beat port restores the same decision at 145 via statistics
at 134, with 36,864 additional staged read bytes. A dedicated
one-beat port also finishes at 206, while two independent read
beats finish at 134.

## Early output and wider filter values

Some finite schedules can move an observation earlier by forwarding
the native issue subresults. For im2col the one-site route at zero
extra descriptor charge can switch two packets at a 32 KiB cap
in settings with irregular signed filters. The corresponding
one-site witness saves 512 bytes on the array input, finishes
at 215 instead of 217, and pays 9,216 extra result bytes and
512 extra speculative write bytes. The all-site alternative can
certify more readout settings but forward more result data.
The largest previously certified 19-packet case is recovered
by the full first output, with no result forwarding.

For Winograd, forwarding one site can move a usable coordinate
from the full-tile tick 156 to as early as 103. An inline observer
can then finish its statistics at 108 while some packets remain
unissued. However, the available coordinate and the grouped
pre-matrix bounds do not certify a narrow plan in any tested
Winograd numerical fixture. This separates the opportunity to
choose before issue from the ability to prove the numerical
choice.

The reported input byte savings are specific to the array feeder.
For dual staging, they are matched byte for byte by the extra
staging writes on the selected packets. For re-gathering, the
extra cache reads are 7.58 times the saved packed feeder bytes.
A comparison of physical energy would price these interfaces
separately and include the avoided array issues, summary logic,
fallback frequency and output taps.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49914748217)
uses fully priced native subresult forwarding and the bank-priced
preview. The [archive index](index.json) binds all three hosted logs,
the input files and the final capsule. The first run used an
optimistic fixed-latency early-output indicator. It remains in the
archive as a control.
