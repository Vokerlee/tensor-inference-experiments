# Value of deciding a convolution lowering before source retirement

Join the archived source-pool bounds and the native LTX conv1 to RMSNorm
quality records. Restrict both routes to the same aligned split-port
mapping, one tick per K256/N128 issue, four ticks per return, local
inverse and 2 MiB result pool. Keep the two source-state issue orders.
Check that a conservative complete spatial staging reservation plus
the archived result peak still fits the same 2 MiB. Add serial
normalization after spatial completion. Sweep source arena limits of
84, 96, 112 and 256 KiB independently of the result pool. A coverage
follow-up adds 512 KiB and 1 MiB because the initial sweep could not
admit either original mode on the largest geometries.
Use archived quality thresholds 1/64 and 1/128.

The fastest certified per-region route is a retrospective, zero-cost
observation benchmark. Compare the best fixed mode per shape and per
operator. Give both fixed controls a free per-region flag directing
ineligible cases to a common fallback. Also permit fallback as an
alternative for every region. Price it at one, two or four times the
slower original lowering for the operator. This is a declared
sensitivity parameter and does not stand for a measured high-precision
route. Count the regions neither tested mode covers separately.

The second retrospective benchmark waits for the complete raw patch
while keeping all its BF16 words. Its preparation calendar starts no
earlier than complete ingress, and its archived matrix and result
times are translated by the corresponding wait. Compute exact source
capacity for those translated acceptance times and the original packet
order, allowing one preparation per tick. The benchmark grants all raw
copies instant availability at the last ingress tick and treats the
error labels as known once those copies are available. No duplicated
preparation, bank read or observer work is charged. This is a
costed what-if with a retention floor and an optimistic timing
assumption, not a causal implementation or an unrestricted oracle
over late schedules. A further optimistic hybrid waits only on
operators for which that decision pays, selected with hindsight. This
prevents the aggregate waiting cost on easy operators from masking
an advantage on the operators with mixed admission. If even the immediate
oracle gains nothing in a
profile, do not develop a runtime selector for these modes there.

## Results

The join covers 105 regions from 20 calls. At 1/64 both modes
pass on every region and hardware capacity and service alone
determine the fastest encoded mode within these menus. Free
per-region knowledge does not improve the fixed control in
any profile at this tolerance. At 1/128 both modes pass in 85,
only im2col in 17, and neither in three. The two shapes cannot
be compared by the aggregate fallback price alone: tight source
caps rule out otherwise valid hardware schedules. The coverage
follow-up admits a feasible order of both modes for every
geometry at 512 KiB, and agrees with 1 MiB in the reported policy costs.

Representative totals at 1/128, in summed model ticks:

| Source cap | Fallback factor | Best fixed by shape | Fixed by operator | Immediate oracle | Wait for complete source on all calls | Selective wait oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 KiB | 2 | 5,711,265 | 5,711,265 | 5,711,089 | 5,817,578 | 5,711,265 |
| 256 KiB | 4 | 6,325,881 | 6,317,923 | 6,310,075 | 6,321,652 | 6,312,139 |
| 512 KiB | 2 | 1,374,901 | 1,374,901 | 1,369,515 | 1,383,422 | 1,371,579 |
| 512 KiB | 4 | 1,390,091 | 1,382,133 | 1,374,285 | 1,388,192 | 1,376,349 |

At full geometry coverage, the best immediate gain over the
operator-specific control is 7,848 ticks (about 0.57%). Choosing
which calls wait preserves up to 5,784 ticks (about 0.42%).
Waiting on all calls loses to the operator-specific control
in all tested cases. The selective gain comes entirely from
calls 25 and 29, both with 256 input channels and two N128 output
panels. At fallback factor four, each call has seven both-admitted
regions and one im2col-only region. On each call the best fixed
control takes 20,840 ticks and the selective wait oracle takes
17,948 (13.9% lower), leaving 2,892 ticks per call before paying
for a real decision and its physical observation path. This
concentration justifies testing observability only on a targeted
case rather than assuming a decoder-wide gain.

For the same geometry, keeping the complete source before
choosing the early mode retains 73,728 raw bytes. The exact
composite pool threshold for the im2col tile-major order moves
from 94,388 to 99,760 bytes, and for Winograd panel-major from
111,668 to 115,716 bytes. At 96 KiB this removes early im2col
tile-major from the translated menu. At 112 KiB it removes the
fast Winograd order. At 256 KiB the delayed schedules fit and
their nominal shifts are 139 and 115 ticks, respectively.
The change concerns all live raw and prepared operands, beyond
a patch-size check.

The eligibility flags are retrospective. The fixed controls
also receive free fallback flags. The coverage figures and
conditional relative RMS use the archived isolated cut. The
higher-precision route, detector, shared ingress copy ports and
downstream task quality remain outside this benchmark. No
population performance or exact hardware time follows.

Run from the root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-ltx-decision-source-cut/replay.py --output /tmp/ltx-decision-source-cut.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50314032043)
checked the calendar and selective-control examples. Both initial sweeps
completed and their shared cost totals agree with the final replay.
[Evidence](evidence.zip) contains the timing and capacity profiles and
every region's route costs. The [hosted log](hosted-log.json.gz) preserves
validation provenance.
