"""Model when packed phase observations can reach an exact return decision."""

from dataclasses import dataclass


def service(items, spacing):
    if spacing is None:
        return 0
    return (items + spacing - 1) // spacing


@dataclass(frozen=True)
class PhaseJob:
    word_probes: int
    message_bytes: int

    @property
    def read_bytes(self):
        return 8 * self.word_probes


@dataclass(frozen=True)
class PhaseProfile:
    lead: int
    words_per_tick: int | None
    read_bytes_per_tick: int | None
    message_bytes_per_tick: int | None
    shared_return: bool = False


@dataclass(frozen=True)
class PhaseEvent:
    observe: int
    read: int
    probe: int
    message_start: int
    message: int
    read_cost: int
    probes: int
    message_bytes: int


def schedule_phase(jobs, matrix_releases, profile):
    """Run an in-order read, word-probe, and metadata pipeline."""
    horizon = -profile.lead
    read_ready = probe_ready = message_ready = horizon
    events = []
    reservations = []
    for job, release in zip(jobs, matrix_releases, strict=True):
        observed = release - profile.lead
        if not job.word_probes:
            events.append(PhaseEvent(observed, observed, observed, observed, observed, 0, 0, 0))
            continue
        read = max(observed, read_ready)
        read_ready = read + service(job.read_bytes, profile.read_bytes_per_tick)
        probe = max(read_ready, probe_ready)
        probe_ready = probe + service(job.word_probes, profile.words_per_tick)
        msg = max(probe_ready, message_ready)
        message_ready = msg + service(job.message_bytes, profile.message_bytes_per_tick)
        cost = job.read_bytes if profile.read_bytes_per_tick is not None else 0
        events.append(PhaseEvent(observed, read, probe, msg, message_ready, cost, job.word_probes, job.message_bytes))
        if profile.shared_return and msg < message_ready:
            reservations.append((msg, message_ready))
    return tuple(events), tuple(reservations)


def suffix_phase_readiness(units, delivered):
    """Only atoms on the suffix's minimum lattice affect its next residue bit."""
    width = len(units[0])
    state = [(None, None)] * width
    suffix = [tuple(None for _ in range(width))]
    for row, event in zip(reversed(units), reversed(delivered), strict=True):
        updated = []
        for exponent, (remaining, when) in zip(row, state, strict=True):
            if exponent is None or (remaining is not None and exponent > remaining):
                updated.append((remaining, when))
            elif remaining is None or exponent < remaining:
                updated.append((exponent, event))
            else:
                updated.append((exponent, max(event, when)))
        state = updated
        suffix.append(tuple(when for _, when in state))
    return tuple(reversed(suffix))


def start_after_reservations(start, duration, reserved):
    for low, high in reserved:
        if high <= start:
            continue
        if start + duration <= low:
            break
        start = high
    return start


def nearest_phase(low, high, exponent, parity):
    """Candidate closest to zero in a binary phase class, independent of the true bit."""
    step = 1 << (exponent + 1)
    residue = parity << exponent
    positive_start = max(low, 0)
    positive = positive_start + (residue - positive_start) % step
    negative_stop = min(high, -1)
    negative = negative_stop - (negative_stop - residue) % step
    candidates = [x for x in (positive, negative) if low <= x <= high]
    return min(candidates, key=abs, default=None)


def useful_phase_requests(bounds, tails, precision, first_eligible_stop=1):
    """Skip phase data with a witness for both values under every covered prefix."""
    lanes = len(bounds[0])
    positive = [0] * lanes
    negative = [0] * lanes
    prefix_unit = [None] * lanes
    needed = [tuple(False for _ in range(lanes))]
    for stop, atom in enumerate(bounds, 1):
        row = []
        for lane, ((low, high, unit, _), future) in enumerate(zip(atom, tails[stop], strict=True)):
            positive[lane] += max(0, high)
            negative[lane] += max(0, -low)
            previous = prefix_unit[lane]
            if unit is not None:
                prefix_unit[lane] = unit if previous is None else min(unit, previous)
            tail_low, tail_high, bits, _ = future
            exponent = bits - 1
            if exponent < 0 or stop < first_eligible_stop:
                row.append(False)
                continue
            witnesses = [nearest_phase(tail_low, tail_high, exponent, bit) for bit in (0, 1)]
            if None in witnesses:
                row.append(False)
                continue
            width = prefix_unit[lane]
            grid = exponent if width is None else min(width, exponent)
            cap = 1 << (precision + grid)
            row.append(any(max(positive[lane] + max(0, z), negative[lane] + max(0, -z)) > cap
                           for z in witnesses))
        needed.append(tuple(row))
    retained = [[None] * lanes for _ in bounds]
    for stop, row in enumerate(needed):
        for lane, required in enumerate(row):
            if required:
                exponent = tails[stop][lane][2] - 1
                for index in range(stop, len(bounds)):
                    unit = bounds[index][lane][2]
                    if unit == exponent:
                        retained[index][lane] = unit
    return tuple(tuple(row) for row in retained), tuple(needed)
