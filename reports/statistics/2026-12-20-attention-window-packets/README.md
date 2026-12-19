# Choosing precision at a K256 transport boundary

## Protocol

The [mean-key signal replay](../2026-12-20-attention-key-mean-mass/README.md)
left open whether a stronger lower mass estimate can help a policy that
commits at a physical packet boundary. Use the same 48 archived PV rows,
K64 nearest-even U4 rounding, and signed receiver tolerance 1/64.
Buffer one contiguous K256 window of up to four K64 blocks. Both tested
selectors have the full window and test the same up to sixteen masks.
They use the same signed interval state from earlier windows, reset
nothing at a boundary, and evaluate admissibility after the window.
The receiver uses only the completed value product.

One selector maximizes logical narrow positions in the window. The
other minimizes 256-byte packets. Compare against exact global packet
selection with the same window boundaries, so a gain over the logical
heuristic cannot be mistaken for a gain over an optimized software
control. Use accumulated mass and the favorable grouped lower bound
from the earlier study and keep one window size throughout.

The exact wide representation is captured FP32 and needs one
padded packet per K64 block. A selected U4 block is re-encoded
losslessly into E4M3FN for transport, using the existing exponent-domain
test. A narrow packet contains at most four adjacent selected blocks
with intersecting scale domains. A wide block closes a narrow run.
No gather through gaps, cross-window packing, mixed-format issue or
V quantization. Compare raw packet count with a separate four-byte scale
charge per low packet and give all controls the same FP32 window storage
and receiver contract. This is a physical LHS packet model. It is not a
claim that an unchanged FP32 V operand and E4M3FN probabilities execute in
one native array issue.

## Results

The receiver enclosures remain valid at every window boundary
and at the independently reconstructed output. A two-window
exhaustive control agrees with all truncated packet searches.
Across the 48 rows the unchanged FP32 policy uses 528 packets.

| Available mass | Selection rule | Low positions | LHS packets | Total payload and scale bytes |
|---|---|---:|---:|---:|
| Accumulated | Logical positions | 23,280 | 293 | 75,700 |
| Accumulated | Packet cost | 21,952 | 289 | 74,400 |
| Accumulated | Offline packet optimum | 21,824 | 285 | 73,352 |
| Grouped estimate | Logical positions | 23,472 | 289 | 74,672 |
| Grouped estimate | Packet cost | 22,272 | 285 | 73,380 |
| Grouped estimate | Offline packet optimum | 22,528 | 276 | 71,056 |

At identical input residency and accumulated mass, switching the
window objective from logical positions to packets saves four
packets and 1,300 bytes. It narrows 1,328 fewer logical positions.
The offline optimum saves another four packets. When buying the
grouped mass estimate, the causal packet selector saves an
additional four packets and 1,020 bytes relative to the same
selector without that information. Seven rows improve in byte
count, including cases with differences in scale metadata. The
grouped offline optimum saves nine packets relative to the
accumulated-mass offline optimum. Eight rows improve in bytes and
seven in packets. These values bound the opportunity of this
specific menu; they are not latency results.

At a nominal 256 B/tick service, the added mass observer's
1,020-byte margin would buy less than four ticks of serialized
traffic across all 48 rows in an idealized aggregate byte model.
This does not pay for observer projections, reduction work or new
staging unless these costs are already hidden or amortized more
widely. The compared selectors share the same 1 KiB of input
window storage for most rows. That amount excludes value
metadata, the receiver state and the mask search itself.

This comparison supports a concrete compiler rule: rank feasible
masks by the physical packet contract, including compatible scale
domains and metadata, rather than by bits in the logical operand.
It does not establish a native array command, an end-to-end speedup,
or a reason for a new mass-observer block. A redesigned packet
contract or a measured shared stage bottleneck would need its own
costed test.

## Reproduction

Run `python3 scripts/compare_attention_window_packets.py` from the repository root.
[result.json](result.json) records all masks and packet counts.
[Hosted run 50541386240](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50541386240)
uses [source 384007b8](https://github.com/Vokerlee/tensor-inference-experiments/tree/384007b80eef86d4ba4deae72bf5a4d13fd60f72).
