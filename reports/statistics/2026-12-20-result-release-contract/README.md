# When a last-reader release can carry a deadline

The [SDXL result-slot experiment](../2026-12-20-sdxl-result-slot-credit/README.md)
showed that a free-slot event can be too late for a useful
decision. This replay asks what can be guaranteed earlier
from the descriptor and its transitive dependencies. The
[ConvNeXt line-ownership experiment](../2026-12-20-gradient-line-ownership/README.md)
provides a second graph with an input rather than output
slot. Both preserve the original arithmetic and transfer
extents. Reproduce the archived calendar hashes before
changing issue order.

## Protected issue contract

At a decision time, remove completed commands and retain the
remaining service of every command already in flight. A
descriptor published at that time may reserve service for
its unfinished predecessor closure. The compiler provides the
closure and conservative durations for its commands. The
scheduler reserves the derived per-port order, so a younger
command cannot take a port before the last protected command on
that port. Other ports remain available, and in-flight work is
never interrupted.

Replay the closure alone to compute the release bound. Follow
that order in the full replay using the actual service lengths.
ConvNeXt's pre-encoding bound gives the encoder two passes
and gives an unannounced append room for two 512 B lines and
one carry tick. An encoded descriptor can supply the actual
line count. The nominal isolated replay and the archived
completion are diagnostic controls. Give the unprotected
suffix the same list scheduling priorities as the protected
suffix to avoid attributing ordinary retiming to the lease.
These are modeled descriptor, resource and timing contracts.
A cheap upper-bound computation in a deployed controller,
bank-specific resources and the cost of publishing the
contract remain open.

## SDXL and ConvNeXt

In SDXL, observe either the spatial GroupNorm root or
readiness of the exact shortcut operand to the final join.
Check both outputs and the one- and two-checkpoint calendars
with two or four remaining producer tiles. The deadline
budget is 8,424 ticks from the prior bounded-wait control.
In ConvNeXt, observe either FC2 issue completion or encoder
completion and bound retirement of the input slot, including
the ordered prefix and any carried byte. Check the first,
middle and final packets in one source cohort and in the
independently captured block. The comparison window is one
512 B landing at 32 B/tick, or 16 ticks.

| Graph and observation | Bounds in model ticks | Effect |
| --- | ---: | --- |
| SDXL, spatial root | 155,376–357,744 | No certificate within the reserve window. Protecting these long closures adds 2,280–6,632 ticks versus equally retimed unreserved issue. |
| SDXL, final shortcut read ready | 2,048 | All tested reads fit the window. Their completion and full finish match unreserved replay. |
| ConvNeXt, FC2 issue complete | 54, 54, 95 | No certificate within one landing. |
| ConvNeXt, encoder complete | 0, 27, 32 | The first retirement is already complete. The other two still miss the window in both blocks. |

For the middle ConvNeXt packet, reservation advances retirement
from 48 to 37 ticks after FC2 issue in both blocks. Overall
completion stays at 10,993 and 11,009 ticks respectively.
The safe upper bound before size disclosure is still 54 ticks.
This separates the observed release improvement from what the
descriptor can promise before its encoded size is known.

In a finite counterexample, a producer takes eight ticks
and its last read takes four. A younger 19-tick request is
released one tick after the decision. Unreserved issue
delays the last read to tick 24. Reserving its port order
makes the 12-tick promise true, while increasing total finish
from 24 to 31. A dependency-only latency bound therefore
requires a port admission contract, and meeting the bound
can increase total latency.

The transfer supports a timed contract for ready or short
closures. The same mechanism affords no early decision in
these tested long closures. Providing free-slot events at
those earlier producers would need different placement or
graph dependencies, or explicit earlier service reservations.

## Reproduction

```sh
python3 scripts/check_result_release_contract.py --group shortcut --output shortcut.json
python3 scripts/check_result_release_contract.py --group gradient --output gradient.json
```

[Results](result.json.gz) come from
[run 50594417256](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50594417256)
at `snapshot/result-release-contract-20261220`.
