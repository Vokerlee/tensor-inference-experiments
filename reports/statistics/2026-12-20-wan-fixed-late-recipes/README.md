# What the paid Wan observation can guarantee

The [after-intake replay](../2026-12-20-wan-after-intake/README.md)
found an addressed pair preserving 4,592 and 4,868 ticks after an
18-tick observation at 16 KiB. This test freezes that exact shared
prefix, both suffix command streams, the common and branch-specific
addresses, and the 3,168 B threshold. It changes no arithmetic.
A held input can use the same commands and addresses, or reject a
command and fall back at the live state where it would fail.

On the two controlled training continuations, substitute only the
last two frame sizes. Test the original sizes, the exchanged suffix,
3,776 B per frame and the 4,608 B raw ceiling. Separately test the
observed fourth frame at its conservative exponent-range bound,
while assigning the raw ceiling to both later frames. Test the
frozen addresses first. As a diagnostic, allow different suffix
addresses while preserving the entire positioned prefix, keeping
the same list of operations and their retimed valid service.

For each of the six archived captures, feed the same early program
and select one of the two frozen suffixes by the existing fourth
frame bound if the early program completes. No command or address
is trained on the held captures. A mismatch rejects the prospective
command before it writes and retains all existing live buffers.
The timing grants instantaneous detection of the bad command.
On rejection the first fallback control searches the fast logical
continuations that never start another pack. It tests the selected
earliest path with fixed prefix addresses. A conservative second
control first spills all live raw inputs and backs all later
arrivals. Both controls charge every transfer and reader from that
checkpoint. For comparison, the
[earlier six-span fixed mode](../2026-12-20-wan-frame-observation-deadline/README.md)
uses one mode sequence with a separate legal schedule for each
captured input.

## Results

Neither suffix packs either of its last two frames. Exchanging
their sizes or increasing them to 4,608 B leaves both finishes
unchanged at 4,592 and 4,868 ticks. This insensitivity holds for
those commands throughout the valid size range, because the
unknown packed sizes are never used.

The size of the observed fourth frame is consequential. Its exact
2,976 B training record fits in the fast branch. Its conservative
3,104 B exponent bound would extend the packed allocation at
address 10,144 into the second frame's packed allocation at
13,120. The frozen branch rejects at tick 2,301. Recompiling
suffix addresses at this bound with the actual prefix still
fixed leaves the retimed 4,604-tick trace unaddressable in
16 KiB. The slow branch uses the fourth frame raw and continues
to reach 4,868 at its 3,744 B observed bound.

| Capture | Common static ticks | Frozen addressed execution | Verified raw evacuation |
| --- | ---: | --- | ---: |
| 60 / 0, training | 5,148 | 4,592 | – |
| 63 / 0, held | 5,148 | 4,592 | – |
| 64 / 0, held | 5,146 | 4,592 | – |
| 94 / 11702, training frame source | 5,180 | Reject second pack at 784 | 7,589 |
| 97 / 11702, held | 5,194 | Reject second pack at 784 | 7,589 |
| 98 / 11702, held | 5,184 | Reject second pack at 784 | 7,589 |

The dense training frame source is distinct from the constructed
slow branch, which preserved three frames from the compressible
source. On the three dense captures, the frozen prefix fails
before the fourth frame can be observed. All three second-frame
packed extents exceed the available 3,264 B at address 13,120.
The no-new-pack logical lower bound is 5,224 ticks and includes
32,256 B of backing traffic. The chosen fastest no-new-pack
trace cannot preserve the prefix addresses. A checked evacuation
instead gives 7,589 ticks and 92,160 B of backing traffic. That is
a constructive fallback, without a claim that it optimizes all
possible physical recovery paths.

The three passing traces reach the same 4,592 ticks and use
9,216 B of backing. The gain is conditional on reaching the
common decision with valid packed extents, and the conservative
bound on the observed frame is already too permissive for its
fast fixed address recipe. This closes the claim that the
fourth-frame threshold alone provides a protected policy on
the archived family. The stress cases do not rule out an earlier
certificate, a different prefix or a different allocator.

Run `python3 scripts/verify_wan_fixed_late_recipes.py --output /tmp/result.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50624373832)
produced [result.json](result.json) from `snapshot/wan-fixed-late-recipes-20261220`.
