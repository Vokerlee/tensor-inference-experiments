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
