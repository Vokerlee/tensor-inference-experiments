# The value of observing a format decision at one Wan graph site

The [native LTX SiLU replay](../2026-12-20-ltx-native-silu-order/README.md)
found a single format mask that transfers across the captured resolutions.
Here a separate [learned Wan convolution archive](../2026-12-17-directional-wan-observer/README.md)
supplies 24 cases at 12 known sites. A site fixes the convolution layer,
temporal-pair index and spatial position. Two calls supply different
activations at each site. The replay uses the original trained W8
coefficient panels, candidate suffix masks, the wide first matrix
output, and the original local, ReLU sum and ReLU difference readers.
A fourth contract requires all three error limits. The readouts and
time profiles are those of the earlier diagnostic.

For each cut and each original tolerance, choose the fastest available
static mask that meets the error limit on every archived input at a site.
The static optimizer sees the whole finite judged set and pays physical
issue and storage service without runtime observation. A separate control
only specializes by layer. The free oracle chooses an admissible mask for
each input. A pair exhibits a split when both inputs can meet the larger
of their two optimum times but no common mask can meet it. This excludes
pairs in which a wide-only input already determines the deadline.
The experiment checks every archived mask in the shared menu and makes
no claim about arbitrary reorderings or untested quantizers.

For the timed comparison, reuse the archived observation and
receiver-service schedules, including source retention, receiver terms
and capacity. A deployment choice can statically bypass observation
when that is faster. Charge the observer on the fallback path too.
Evaluate an exact per-input oracle on the paid calendar to distinguish
late commitments from lack of information. Other diagnostics substitute
the exact relative-error denominator, exact preactivation errors or
exact nonlinear-receiver errors while leaving the calendar unchanged.
The diagnostic inputs are granted without extra work only to measure
their possible value. They are unavailable to the implemented guard.

## Results

At the same compiled site in layer 14, temporal pair 0 and
spatial position 0, calls 60 and 94 require different masks to
reach 117 ticks at a local relative limit of 1/256. Call 60 can
use a 5-, 8- or 9-packet narrow suffix at that deadline. Call
94 can use only the 4-packet suffix. The 4-packet suffix has
0.421% local error in call 60, while the 5-packet suffix has
0.389%. Widening one more packet therefore does not necessarily
improve this receiver. The fastest common schedule uses two
narrow packets and costs 119 ticks per input. The free oracle
costs 112 and 117 ticks. This is a finite witness to a split
after the static layer and position are already known.

Across the 24 inputs, compare summed independent model ticks
at the tolerances giving the largest observed per-site oracle
margin for each reader. These sums are not pipelined latency.

| Reader and limit | Best fixed per site | Free oracle | Oracle on paid calendar | Implemented guard or bypass |
| --- | ---: | ---: | ---: | ---: |
| Local, 1/256 | 2,812 | 2,771 | 2,773 | 2,812 |
| ReLU sum, 1/256 | 2,812 | 2,780 | 2,784 | 2,812 |
| ReLU difference, 1/32 | 2,858 | 2,814 | 2,816 | 2,858 |
| All three, 1/32 | 2,858 | 2,814 | 2,816 | 2,858 |

At the joint limit of 1/32, merely granting the exact receiver
denominator or the exact nonlinear numerator under the other
archived bound leaves 2,858 ticks. Granting both the exact
preactivation error vector and exact receiver denominator moves
the total to 2,844. The remaining distance to 2,816 includes
uncertainty about the nonlinear response. The paid calendar
alone leaves 42 of the free oracle's 44 model ticks. A faster
version of the same observer would therefore leave the main
numerical obstruction. In this menu the fixed site policy is the
better deployment choice. The target for a different observer
is a cheap joint certificate of propagated error and receiver
scale available before the formats are locked.

The 24 cases are matched calls on three trained convolution
layers. This archive comparison evaluates local requirements,
including imposed readouts, without evaluating the downstream
decoder or claiming that the split generalizes to other inputs.

## Reproduction

Run `python3 scripts/compare_wan_observer_value.py --output /tmp/wan-observer-value.json`.
The [initial replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50580846197)
and [diagnostic replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50580907737)
agree on the overlapping groups and choices. The latter produced
[result.json](result.json) from `snapshot/wan-observer-value-20261220`.
