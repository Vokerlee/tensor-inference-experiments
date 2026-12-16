# Ordered preparation and retirement under buffer limits

The model fixes an upstream raw read calendar from the
[banked source replay](../2026-12-16-banked-compact-observer) for each
im2col and Winograd profile. It then varies the post-read preparation
and retirement calendar of the two neighboring convolution tiles.
Prepared packet identity is the original FIFO index. Each raw word is
released only when its final preparation user starts. The prepared
queue retires at separate unit tickets, spaced two ticks apart in the
wide reference. The comparison uses 64-byte raw words and uniform
512-byte prepared packets unless a fixed compact mask is specified.
It models these interfaces independently of numerical format admissibility
and does not rerun an upstream bank arbitration after retiming.

## Exact responsibilities of the solvers

- With fixed births, reversing time turns the labeled retirement problem
  into the earlier fixed-retirement flow. It preserves per-bank windows,
  aggregate service per tick, and fixed external reservations.
- If both endpoint windows are ordered by the same FIFO identity, independently
  sorting a feasible inventory flow's births and deaths recovers the labeled
  schedule. The flow blocks same-boundary consumption of newly born data.
  The order condition matters. In a control, both labels can be served alone
  and require the same early ingress slot to meet their respective windows.
  An anonymous flow incorrectly accepts them by exchanging identities.
- A separate raw-cache cap becomes a bound on how many preparation jobs must
  already have started at each raw arrival. The flow enforces the resulting
  tightened producer deadlines. This jointly minimizes the prepared slot cap
  under the separate raw cap and the fixed service calendars.
- A shared byte cap can instead be evaluated exactly by a FIFO state with the
  preparation-start count, retirement count, and the publication mask of the
  finite preparation pipeline. The state minimizes the simultaneous raw and
  prepared occupancy. It works with predetermined heterogeneous packet sizes
  by using their prefix sums. Dedicated in-flight pipeline registers are
  outside these two stores.

For the compact-pattern control, retain two archived coallocated precision
masks and the original packet ordering. A compact packet may publish after
the earlier witness's recorded issue time. At each packet, compare an
ungated wide route, a gated wide route, and the same gated releases with
the compact payload sizes. All three use a common latest publication
boundary per packet and the same feeder deadline. This separates gate delay
and payload size from simply allowing later preparation. The nominal wide
window remains a fourth control. The compact profile also reserves the
declared four 64-byte metadata slots. No new numerical admission is assumed.
The common feeder deadline and wide ticket spacing keep the comparison
focused on storage. The study does not claim target cycles or energy for
either path.

## Results

The hosted replay checks 608 exhaustive control cases across the fixed-birth,
FIFO window, separate raw-cap, shared-cap and heterogeneous-payload models,
plus a label counterexample and a same-boundary retirement control. Both
hardware lowerings have 32 feasible fixed upstream profiles. The zero-slack
prepared-buffer results are as follows. The raw cap is set at the peak of the
original raw-copy calendar for each profile.

| Path | Median prepared slots in the reference | Exact minimum under the raw cap | Profiles with fewer prepared slots |
| --- | ---: | ---: | ---: |
| im2col | 18.5 | 17 | 16 / 32 |
| Winograd | 8.5 | 7 | 16 / 32 |

Minimizing the prepared queue under that raw cap decreases simultaneous
bytes in 16 im2col profiles and three Winograd profiles. It increases them
in nine Winograd profiles. The raw cap constrains the magnitude of the raw
peak, while the combined peak also depends on which raw words and prepared
packets coexist at a boundary. With 32 additional raw words available the
best witnessed prepared-slot-minimizing calendar reduces simultaneous bytes
in 16 Winograd profiles and increases them in none. The separate-flow solver
optimizes prepared slots, so these combined values concern its witnesses.

The shared-budget dynamic program independently optimizes 32 selected
profile/deadline pairs. At each tested pair its optimum is matched by at
least one of the recorded separate-cap witnesses. This is a result for the
tested grid. The shared optimizer still matters for interpreting the joint
cost when the separate targets or the packet sizes change. Fixed format
patterns can use a size prefix sum. If the sizes are chosen dynamically,
identical counts and total bytes need not imply identical bytes freed by the
next FIFO retirement.

At the common final feeder deadline and common latest publication windows,
retaining the archived narrow choices gives the following exact shared peak
estimates. Both gated variants use the same release windows. The reserve is
added to the compact variant's peak because that route carries the metadata.

| Fixed two-tile pattern | Wide, no gate | Wide with gate | Compact with gate, data only | Compact with metadata reserve |
| --- | ---: | ---: | ---: | ---: |
| im2col, 43 narrow packets | 9,728 B | 9,728 B | 9,728 B | 9,984 B |
| Winograd, 25 narrow packets | 9,728 B | 10,240 B | 9,984 B | 10,240 B |

For this im2col pattern the joint peak is determined by raw retention and
one wide prepared packet. Reducing the other packets gives no further
peak benefit. For this Winograd pattern the format gate adds 512 bytes to
the minimum data peak of the wide route. The smaller packets recover
256 bytes at the same gated release times, which matches the metadata
reserve. This compares deterministic feeder windows and fixed masks. The
solver does not move the observation or choose a new mask.

The [archive index](index.json) binds all five hosted logs. The
[final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49906708690)
reproduces the uniform-stage results and the compact comparison with matched
latest-publication windows. The third run stopped because the selected
banked evidence archive was missing from its sparse checkout. The fourth
adds that input. Its nominal-wide control has earlier latest-publication
windows than its gated variants and is retained as a distinct check in
the final replay.
