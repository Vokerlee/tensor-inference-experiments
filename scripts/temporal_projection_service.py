"""A finite two-frame projection schedule. Times are integer model ticks."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from itertools import product


K_PANELS = 9 * 8
PROGRAM = 64  # one 128 x 128 signed-byte block at 256 B/tick
RETURNS = ("each", "local")
ORDINARY = ("fine", "coarse", "serial")
CONCURRENT = "paired"


@dataclass(frozen=True, order=True)
class Prefix:
    panels: int
    mode: str


@dataclass(frozen=True, order=True)
class Option:
    early: int
    remaining: int
    first: Prefix
    middle: Prefix

    def finish(self, gap):
        return max(self.early, gap) + self.remaining

    def describe(self, gap):
        return dict(asdict(self), finish=self.finish(gap))


def memory(rows):
    # Explicit reservations, not byte counts for a whole decoder.
    if not 1 <= rows <= 64:
        raise ValueError("two input frames of at most 64 spatial rows required")
    arguments = dict(
        raw_frames=2 * rows * 1024 * 2,
        input_stages=2 * rows * 256,
        streamed_weights=2 * 128**2,
        step_mask_and_address_lists=16 * 1024,
    )
    scratch = 2 * rows * 128 * 4
    results = dict(
        scratch=scratch,  # two full ordinary fields or a sum and its difference
        parked=2 * rows * 128 * 7,
        projections=4 * rows * 128 * 4,
        output=2 * rows * 128 * 4,
        weight_scales_and_bias=128 * 8,
    )
    if scratch > 128 * 1024 or max(sum(arguments.values()), sum(results.values())) > 2**21:
        raise ValueError("outside the declared storage contract")
    return dict(arguments=arguments, results=results)


def transfer(rows, fields=1):
    # Signed 32-bit main field and, when needed, packed 24-bit differences.
    return 2 * rows + (fields - 1) * ((3 * rows + 1) // 2)


def chain(panels, issues, port, retention):
    """One homogeneous command from first weight to last issued row.

    An interior K boundary either keeps live state in the matrix scratch
    or streams it out and back while programming the next weight block.
    The caller owns initial restore and final publication.
    """
    if not panels or not issues:
        return 0
    boundary = max(PROGRAM, 2 * port) if retention == "each" else PROGRAM
    return PROGRAM + panels * issues + (panels - 1) * boundary


def price(prefix, counts, retention, shared):
    """Return early and remaining costs for W- or the shared W0.

    For W0 the second frame always needs all panels. Combine its rows
    with any unstarted first-frame rows and with selective replay.
    """
    n = sum(counts.values())
    panels, mode = prefix.panels, prefix.mode
    paired_state = mode in ("serial", CONCURRENT)
    state = transfer(n, 2 if paired_state else 1)
    if paired_state:
        misses = counts["fallback"]
    else:
        misses = n - counts["zero"] - counts.get(mode, 0)
    early = late = 0
    if panels:
        early = chain(panels, n * (2 if mode == "serial" else 1), state, retention)
        early += state
        # The scale scan already identifies valid rows. Drop misses without
        # reading them back. A coarse row need not load the correction.
        late = transfer(n - misses)
        if paired_state:
            needed = counts["fine"]
            late += (3 * needed + 1) // 2 + needed
        replay = misses + shared * n
        late += chain(panels, replay, transfer(replay), retention)
    # A row's next K block must see the accumulated prefix. Local scratch
    # covers both output blocks, including the repair-to-suffix boundary.
    remaining = K_PANELS - panels
    rows = (1 + shared) * n
    if panels and remaining and retention == "each" and (shared or misses):
        late += max(0, 2 * transfer(misses + shared * n) - PROGRAM)
    late += chain(remaining, rows, transfer(rows), retention)
    late += transfer(rows)
    return early, late


def choices(counts, retention, modes):
    """Enumerate both prefix lengths and their encodings independently."""
    n = sum(counts.values())
    candidates = [Prefix(0, "wait")]
    candidates.extend(Prefix(k, mode) for k in range(1, K_PANELS + 1) for mode in modes)
    sides = [
        [(p, *price(p, counts, retention, shared)) for p in candidates]
        for shared in (False, True)
    ]

    # Each frame takes eight 128-lane raw transfers per site, then a
    # single window maximum pass. The second frame is produced externally.
    prepare = 9 * n
    plus = chain(K_PANELS, n, transfer(n), retention) + transfer(n)
    # Read four products, form shared contribution, two additions and
    # two scaled/biased outputs, then store both FP32 rows.
    retire = 4 * transfer(n) + 5 * n + 2 * transfer(n)
    for (first, pre_a, post_a), (middle, pre_b, post_b) in product(*sides):
        # Preprogram the guaranteed first W+ panel ahead of disclosure.
        # Only one context survives. Observe frame 1 after the gate.
        early = prepare + pre_a + pre_b + PROGRAM
        remaining = prepare + plus - PROGRAM + post_a + post_b + retire
        yield Option(early, remaining, first, middle)


def frontier(options):
    """Pareto frontier for completion max(early, gap) + remaining."""
    fastest = {}
    for option in options:
        other = fastest.get(option.early)
        if other is None or option < other:
            fastest[option.early] = option
    result = []
    for option in sorted(fastest.values()):
        if not result or option.remaining < result[-1].remaining:
            while result and result[-1].finish(0) >= option.finish(0):
                result.pop()
            result.append(option)
    return result


def winning_intervals(ordinary, augmented):
    """Integer gaps with strictly earlier completion. None denotes infinity."""
    # A minimum of max(a, gap)+b changes slope only at a record release
    # or the intersection of an earlier ramp with a later flat segment.
    def envelope(options):
        turns = [b.finish(0) - a.remaining for a, b in zip(options, options[1:])]
        times = set(turns) | {opt.early for opt in options}
        return times, lambda gap: options[bisect_right(turns, gap)].finish(gap)

    old_times, old = envelope(ordinary)
    new_times, new = envelope(augmented)
    points = sorted({0} | old_times | new_times)

    def gain(gap):
        return old(gap) - new(gap)

    spans = []
    for lo, end in zip(points, points[1:] + [None], strict=True):
        hi = end - 1 if end is not None else None
        a, b = gain(lo), gain(hi if hi is not None else lo)
        assert min(a, b) >= 0
        if not a and not b:
            continue
        if not a:
            lo += 1
        if not b:
            hi -= 1
        if spans and spans[-1][1] + 1 == lo:
            spans[-1][1] = hi
        else:
            spans.append([lo, hi])
    return spans


def compare(counts):
    n = sum(counts.values())
    gap = 4 * 8 * n
    results = dict(gap=gap, reserved=memory(n))
    for retention in RETURNS:
        ordinary = frontier(choices(counts, retention, ORDINARY))
        paired = frontier(choices(counts, retention, (*ORDINARY, CONCURRENT)))
        def earliest(menu):
            return min(menu, key=lambda opt: (opt.finish(gap), opt))

        wait = next(choices(counts, retention, ()))
        detail = {
            "ordinary_oracle": earliest(ordinary).describe(gap),
            "augmented_oracle": earliest(paired).describe(gap),
            "wait": wait.describe(gap),
            "advantage_intervals": winning_intervals(ordinary, paired),
        }
        # These choices use only geometry and deadline. Future flags affect
        # replay charges but cannot enter the admission decision.
        for mode in (*ORDINARY, CONCURRENT):
            viable = (opt for opt in choices(counts, retention, (mode,)) if opt.early <= gap)
            best = max(viable, key=lambda opt: (opt.first.panels, opt.middle.panels), default=wait)
            detail[mode] = best.describe(gap)
        results[retention] = detail
    return results
