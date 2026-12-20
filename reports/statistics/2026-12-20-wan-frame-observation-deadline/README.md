# When the Wan placement choice needs an observation

The [joint placement comparison](../2026-12-20-wan-joint-frame-window/README.md)
found a static three-frame improvement on part of the archive.
This test asks whether the early choice can be delayed, and whether
a rule that reads one frame can match a strong fixed choice with
identical arithmetic and hardware limits.

## Deadlines and fixed placement

Keep the serial 640-tick intake cadence and the original local
Winograd graph and capacities. For each of the winning joint
placements, move the release of its first packing decision, or
all three placement decisions, to after each successive frame has
fully landed. Reoptimize all permissible orders at every release.
The test records both the earliest finish and a physical address
witness when found. A slower or infeasible case applies to the
declared placement and decision release.

For the static comparison, record the earliest modeled finish for
every fixed frame-mode tuple that can finish by the existing
backing-only witness. The same tuple must work on all six spans.
Give it separately optimal retiming for each span. Choose minimum
worst completion first and minimum sum completion second. This
is a strong fixed-placement control with advance knowledge of
sizes for retiming. The complete per-input placement provides a
comparison with more information.

For the common-prefix control, combine one archived prefix with
a different archived suffix in the finite size model. Both
branches share actual frame history before the first difference.
At the first differing intake, grant full suffix knowledge as
an optimistic disclosure. Enumerate all shared predecessor
states and test the best continuation on each branch. The
composite is a controlled size-model fixture. The timings are
not measurements of a video generated from composed tensors.

## First-frame policy with compiled commands

For each of the nine BF16 packets in the first frame, count
the bits needed to represent its exponent range using the
minimum exponent as a base. The no-escape packet uses the three
header bytes, the original 256 sign-and-fraction bytes and the
packed exponent deltas. Round to the original 32 B allocation
unit and allow raw storage when that is smaller. Verify against
the original lossless encoder on the authenticated packets.
This yields a conservative bound on the first frame's packed
size without querying any later frame.

Use one training span per class to choose the midpoint threshold
and the two previously compiled command orders with their
address assignments. On the other four spans, choose only
from the first-frame bound and replay the prescribed commands.
An operation can use the actual size of an already landed
frame; future sizes cannot change command order or offsets.
Price 0, 9 and 18 serialized observer ticks before the first
command after intake. Also compute the largest observer delay
that preserves the resulting finish. Test first-fit allocation
as a separate comparison. Exact output operands remain common
to both compiled recipes.

Finally replay the first recipe on a synthetic size sequence
that preserves its first frame and uses the other training
span's suffix. If a command becomes infeasible, give an
optimistic recovery mechanism the complete suffix at that
point. This diagnostic can retime future logical operations
but preserves the attained live state. Any feasible
continuation would still need a physical address check against
the slots that already hold data. The held captures are from
the same archived setup and the threshold uses a retrospective
two-span split.

## Results

| Arena and read port | Best common fixed placement, ticks | Causal replay, ticks | Backing traffic on the three more compressible spans |
| --- | ---: | ---: | ---: |
| 12 KiB, 128 B/tick | 3448 on all six | 3445 on three, 3448 on three | 23,040 to 9,216 B |
| 16 KiB, 32 B/tick | 5146–5148 on three, 5180–5194 on three | 4592 on three, same 5180–5194 on three | 32,256 to 9,216 B |

The single threshold was 3168 B in both geometries. Both compiled
recipes used the addresses from their training spans successfully
on the four remaining spans. Charging 9 or 18 observer ticks
preserved all finishes. The inexpensive-to-pack recipe kept its
finish with up to 370 or 262 observer ticks, respectively, in the
original command order. First-fit failed within the modeled
arena on all six spans in each geometry.

The winning placement at 12 KiB no longer fits if its first pack
is deferred until the second frame has landed at tick 784. At
16 KiB the placement can wait until that point and still finish
at 4592, with a different command schedule and verified addresses.
Waiting for the third frame gives 4828–4829. Waiting for the fourth
frame makes that placement infeasible. These are placement-specific
release constraints.

In the same-first-frame suffix control at 16 KiB, the first-frame
policy chooses the wrong compiled recipe. Upon its first infeasible
operation, the best logical recovery finishes at 5552, compared
with 5180 when the full sizes are available initially. At 12 KiB
the corresponding recovery can still match the 3448-tick finish.
In the separate shared-state test, one or more states preserved
both optimal logical finishes even with three equal prefix frames
in each geometry. That test grants the full suffix at the first
differing intake and compares finish only. Together these cases
locate the loss in the particular early action rather than proving
that any causal policy must incur it.

The four test spans share the archive setup with the two used to
select the threshold and recipes. The experiment establishes a
deployable command and address choice within the model and a
failure mode outside the tested input class. End-to-end throughput,
hardware costs for the exponent observer, address-safe recovery
and transfer to independent captures remain to be verified.

## Reproduction

The inputs are the [joint placement records](../2026-12-20-wan-joint-frame-window/README.md)
and six authenticated calls from the existing
[Wan capture](../2026-12-01-wan-heldout-baselines/evidence.json).
Use Python with NumPy 2.5.4.

```sh
python3 scripts/wan_frame_observation_deadline.py --read-port 128 --output deadlines-128.json
python3 scripts/wan_frame_observation_deadline.py --read-port 32 --output deadlines-32.json
python3 scripts/wan_prefix_size_policy.py --output policy.json
```

[Deadline records](deadlines.json.gz) come from
[run 50591705238](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50591705238)
at `snapshot/wan-frame-observation-deadline-20261220`.
[Policy records](policy.json.gz) come from
[run 50591771459](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50591771459)
at `snapshot/wan-prefix-size-policy-20261220`.
