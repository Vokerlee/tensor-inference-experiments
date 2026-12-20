# Joint deadline and physical-prefix screening

A compiler can reject a proposed schedule before constructing it if its required
operations cannot fit their release and deadline windows, or if an address has
to be overwritten before its last read. A runtime format choice adds another
requirement. Its accepted and fallback routes must share one physical execution
prefix until the observation is available. This replay measures the additional
exclusions from enforcing the shared dependencies.

| Archived workload | Candidates | Separate exclusions | Joint exclusions | Feasible witnesses | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| SANA QKV, narrow ports | 18 | 12 | 12 | 3 | 3 |
| SANA QKV, wide ports | 18 | 12 | 12 | 0 | 6 |
| SDXL, four DMA/tail profiles combined | 24 | 0 | 0 | 12 | 12 |
| Attention P/V, case 12 | 22 | 3 | 18 | 0 | 4 |
| Attention P/V, case 21 | 15 | 2 | 2 | 7 | 6 |

For [SANA](../2026-12-20-sana-qkv-boundary-exchange/README.md) and
[SDXL](../2026-12-20-sdxl-neighbor-range-migration/README.md), the separate
check applies the address ordering and port-window constraints independently.
The joint check also propagates the last-reader dependencies into the port
windows. Both use the same incumbent output deadlines and compare against
the archived scheduler witnesses. Propagation gives no additional exclusions
on either workload.

For the [attention P/V replay](../2026-12-20-attention-late-reader/README.md),
the test enumerates optimistic counts of preparations per row by the time the
paid observer completes. It grants each row its own preparation budget and
allows one preparation to be in progress. It checks capacity and an optimistic
fallback finish before requiring identical physical packet actions in the two
prefixes. The exact finite scheduler checks witnesses separately.

For example, case 12 with a single late reader, a resident 128-wide BF16
packet and 4,096 B of capacity passes both separate relaxations at observer
tick 101 and fallback deadline 949. The only shared operation counts with
matching packets would have zero completed preparations. The fallback misses
its deadline with that count. At every nonzero common count, the first packet
already differs (128-wide BF16 versus 256-wide direct). The two separate
relaxations therefore admit a candidate that cannot satisfy the common prefix.
Passing a relaxation leaves exact feasibility open.

The joint screen excludes no recorded feasible witness. The additional
exclusions are localized to one attention case. A retained-address dependency
alone is insufficient to predict whether the screen will help. The diagnostic
identifies a compiler action: avoid constructing adaptive plans whose required
pre-observation actions already disagree. The result measures archived graph
cuts and modeled ticks, with whole-network quality and hardware timing outside
its scope.

## Reproduction

Run `python3 scripts/compare_contract_address_windows.py --case CASE --output result.json`
from the repository root, with `CASE` set to `sana`, `sdxl` or `attention`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50606148733)
checked all three. The compressed result records each candidate, the screen
outcome and the available witnesses.
