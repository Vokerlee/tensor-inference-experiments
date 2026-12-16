# Joint attention packets and shared-link schedules

The experiment reuses the captured DINOv3 probability and value
operands and the [shared staging model](../2026-12-16-attention-shared-staging/README.md).
The wide branch uses BF16 and 128 keys per issue. The narrow branch
uses directly rounded E4M3FN probabilities and 256 keys per issue.
The final packet permits a padded tail. The represented value operand
is fixed across paths. For each row, all aligned partitions passing
the previous signed receiving-interval tolerance are enumerated.
The tolerance is measured relative to the matched wide reference.
The audit also recomputes drift relative to the original capture.

The issue-first control keeps **every** admissible path with the
minimum issue count for its row, then jointly selects paths,
interleaves queries, chooses panel residency and schedules the
link. The unconstrained optimizer can also choose any longer
admissible path. Both hold one retained value panel and one
staged issue, preserve each query's issue order, and return a
single 512-byte FP32 result after local accumulation. A row
credit is occupied until its result leaves the same link used
for preparation. The time model charges 1 tick for the LHS,
128 for loading a missing 32 KiB panel, and 2 for a return.
Only the matrix issue duration is swept (4, 64 and 256 ticks).

The exact search stores the legal continuation set for each
row prefix, the resident panel, staging state and ordered
pending returns. At equal discrete states, earlier resource
clocks dominate later ones. A lower bound on outstanding
link and matrix work prunes labels that cannot improve a
witness. A separate certificate enumerates path combinations,
relaxes scheduling and uses each combination's issue count
and distinct panel count to bound its best completion.
The independent replayer rebuilds the admissible paths,
checks selected receiver errors, cache transitions and
link dependencies, and exhaustively checks four small
two-query controls. The search has the complete archived
operands available. It is an offline oracle for the finite
architecture model.

## Short and long captured rows

For six heads at resolution 256, the 72 cases vary the allowance
denominator, one or two row credits, and matrix duration. The
unconstrained optimum always matches the strongest issue-first
optimum. Keeping every minimum-issue path and synthesizing the
order improves 12 of the previous fixed individual schedules.
It improves four even when compared with the best previous
individual, shared or all-BF16 schedule. For head (5, 0) at
denominator 64 with two row credits and four matrix ticks,
completion improves from 796 to 671 ticks. The archive checks
576 receiving outputs across both new policies, with 252 of
288 passing for each policy relative to the original capture.
All admitted schedules satisfy the signed tolerance relative
to the matched reference.

For each of six heads at resolution 512 and each denominator,
one two-query pair is chosen **before timing**. The rule selects
the largest separation of the relaxed shared-link bounds with
and without the minimum-issue restriction at four matrix ticks,
breaking ties by the number of admissible paths and then row
order. The 36 cases for these pairs use two row credits. In 11
of them, the joint optimum selects more matrix issues and
finishes sooner. In six cases, the unrestricted witness is
strictly below the independent lower bound of every
minimum-issue plan. The reported frequency applies to the selected pairs.

For the resolution-512 head (5, 0), compare query indices 1 and
3 (zero-based) at denominator 64. At four matrix ticks:

| Policy | Matrix issues | Loaded panels | Minimum completion ticks |
| --- | ---: | ---: | ---: |
| Minimum issues per query | 10 | 8 | 1,046 |
| Joint precision and scheduling | 12 | 6 | 804 |

The joint plan uses the same partition for both rows. It first
uses three BF16 ranges up to key 384, then two full FP8 ranges
and the FP8 tail. The auditor independently bounds every
10-issue plan from below by 1,038 ticks, even before staging
and credit delays. At 64 ticks the same pair gives 1,226 versus
1,224. At 256 ticks both policies attain 2,691. The longer
partition's benefit depends on the matrix service rate. All 144
high-resolution output checks pass against the captured product
at their declared allowances. These checks measure error on the selected local products.

## Controlled relaxation test

The constructed two-query control keeps both rows on three
shared BF16 panels at the tighter allowance. The looser
allowance adds an option replacing the first two panels of
one row with a single wider issue. At four ticks per matrix
issue the tight case takes 405 ticks with six issues and
three loads. The loose issue-first policy now requires the
five-issue plan, with four loads and 526 ticks. The loose
joint optimizer retains the 405-tick schedule. Exact merge
enumeration independently verifies these traces and rules
out any faster candidate in the control. The constructed admissibility menu isolates
why widening an error budget can worsen a heuristic even
though it cannot worsen the joint optimum.

The [initial run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49841343681)
covers the short rows. The [expanded audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49842025987)
adds the long pairs and the relaxation control. The [archive index](index.json)
binds both prior result archives, the frozen code and the expanded job log.
The verification covers the declared model rates and the offline
precision search with complete archived operands.
