"""Audit SANA residual aliasing and exact static calendars on single-port banks."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
PANELS = 9
LANES = 128
WORD = 2 * LANES
ROWS = 2


def bank_map(banks, striping):
    count = PANELS * ROWS
    if striping == "stream":
        return tuple(i % banks for i in range(count))
    if striping == "panel":
        return tuple((i % PANELS) % banks for i in range(count))
    return (0,) * count


class ReusableAddresses:
    """Track free SRAM words within each bank under ordered panel dispatch."""

    def __init__(self, bank, words, mode):
        self.bank = bank
        self.words = words
        self.mode = mode
        self.count = len(bank)
        self.prefix = [[sum(x == b for x in bank[:n]) for b in range(len(words))]
                       for n in range(self.count + 1)]
        assert all(amount >= self.prefix[-1][b] for b, amount in enumerate(words))
        previous = {}
        self.previous = []
        for i, b in enumerate(bank):
            self.previous.append(previous.get(b))
            previous[b] = i
        if mode == "previous":
            assert all(words[b] > self.prefix[-1][b] for b in previous)
        else:
            assert mode == "pool"

    def allowed(self, read, write, drain, extra_done, panel):
        if self.mode == "previous":
            return extra_done or self.previous[write] != panel
        bank = self.bank[write]
        raw = self.prefix[-1][bank] - self.prefix[read][bank]
        if not extra_done and panel < read and self.bank[panel] == bank:
            raw += 1
        output = self.prefix[write][bank] - sum(
            self.prefix[row * PANELS + words][bank] - self.prefix[row * PANELS][bank]
            for row, words in enumerate(drain))
        return raw + output < self.words[bank]


def calendars(banks, stripe_pair, alias, interval, drains, staging, queue_limit, *,
              live_limit=None, optional_skip_read=None, skip_capture=None, capture_slot=False,
              address_plan=None, deadline=None, late_deadline=None, bank_capacity=None,
              branch_tick=None, reserved_reader=None):
    """Enumerate every ordered read/write and unordered row-drain choice.

    A read consumes a ready projection and one original skip word. An ordered
    write from the staging queue becomes eligible the next tick. A complete
    row may drain one panel per tick, using the same banks as join traffic.
    The fixed projection stream is charged separately; no compressed code
    or task tolerance is involved.
    """
    count = PANELS * ROWS
    incoming, outgoing, output_phase = stripe_pair
    bank = bank_map(banks, incoming)
    output = bank if alias else tuple((b + output_phase) % banks
                                      for b in bank_map(banks, outgoing))
    configuration = dict(banks=banks, input_striping=incoming, output_striping=outgoing,
                         output_phase=output_phase, alias=alias, interval=interval,
                         drains=drains, stages=staging, queue_limit=queue_limit)
    arrivals = tuple(i * interval for i in range(count))
    first = optional_skip_read is None
    assert skip_capture in (None, "fanout", "copy")
    assert skip_capture is None or not first
    assert not capture_slot or skip_capture is not None
    if optional_skip_read is not None:
        panel, earliest = optional_skip_read
        assert 0 <= panel < count and earliest >= 0
    placement = None
    if address_plan is not None:
        assert not alias and not skip_capture and bank == output
        placement = ReusableAddresses(bank, *address_plan)
    if first:
        panel = None
    if late_deadline is not None:
        assert not first and earliest <= late_deadline
    if branch_tick is not None:
        assert not first and deadline is not None and 0 <= branch_tick <= earliest
    if reserved_reader is not None:
        reserve_ticks, transfer = reserved_reader
        assert transfer in ("bank", "saved") and bool(skip_capture) == (transfer == "saved")
        assert earliest == late_deadline == max(reserve_ticks)
    else:
        reserve_ticks, transfer = (), None
    start = (0, 0, (0,) * ROWS, first, False)
    end = (count, count, (PANELS if drains else 0,) * ROWS, True, False)
    layers = [{start: None}]
    origins = {start: 0}
    boundary = ()
    successful_origins = 0
    bound = count * 4 * interval + (0 if first else earliest)
    for tick in range((bound if deadline is None else min(deadline, bound)) + 1):
        layer = layers[-1]
        if tick == branch_tick:
            boundary = tuple(layer)
            origins = {state: 1 << index for index, state in enumerate(boundary)}
        if branch_tick is not None and end in layer:
            successful_origins |= origins[end]
        if branch_tick is None and end in layer:
            events = []
            state = end
            for previous in reversed(layers[1:]):
                state, events_at_tick = previous[state]
                events.append(events_at_tick)
            events.reverse()
            break
        if not layer and branch_tick is None:
            return dict(**configuration, feasible=False)
        arrived = bisect_right(arrivals, tick)
        next_layer = {}
        next_origins = {}

        def add_transition(after, previous, actions):
            next_layer.setdefault(after, (previous, actions))
            if branch_tick is not None:
                next_origins[after] = next_origins.get(after, 0) | origins[previous]

        for state in layer:
            read, write, drain, extra_done, held = state
            if transfer == "saved" and tick in reserve_ticks and not held and not extra_done:
                continue
            if late_deadline is not None and tick > late_deadline and not extra_done:
                continue
            if arrived - read > queue_limit:
                continue
            if live_limit is not None and count - sum(drain) + arrived - read > live_limit:
                continue
            ready_read = arrived > read
            # Writes retire from the old queue before this tick's read enters.
            options = []
            for do_write in range(1 + (write < read)):
                if do_write and placement is not None and not placement.allowed(read, write, drain, extra_done, panel):
                    continue
                if do_write and alias and not extra_done and not held and write == panel:
                    continue
                for do_read in range(1 + ready_read):
                    if read + do_read - write - do_write > staging:
                        continue
                    used = []
                    actions = []
                    if do_write:
                        used.append(output[write])
                        actions.append(("write", write))
                    if do_read:
                        used.append(bank[read])
                        actions.append(("read", read))
                    if len(set(used)) != len(used):
                        continue
                    options.append((do_read, do_write, drain, actions))
                    if not drains:
                        continue
                    for row, retired in enumerate(drain):
                        if retired == PANELS or write < (row + 1) * PANELS:
                            continue
                        index = row * PANELS + retired
                        if output[index] in used:
                            continue
                        after = list(drain)
                        after[row] += 1
                        options.append((do_read, do_write, tuple(after),
                                        actions + [("drain", index)]))
            for do_read, do_write, after, actions in options:
                prefix = (read + do_read, write + do_write, after)
                occupied = {bank[i] if op == "read" else output[i] for op, i in actions}
                if tick in reserve_ticks and (transfer == "bank" and bank[panel] in occupied
                                              or transfer == "saved" and do_write):
                    continue
                if bank_capacity is not None and not bank_capacity(write, *prefix):
                    continue
                pending = prefix[0] - prefix[1]
                fanout = skip_capture == "fanout" and not held and not extra_done and do_read and read == panel
                keep = held or fanout
                captured = actions + [("capture_fanout", panel)] if fanout else actions
                if pending + (keep and not capture_slot) <= staging:
                    add_transition((*prefix, extra_done, keep), state, captured)
                if extra_done:
                    continue
                unoverwritten = not alias or prefix[1] <= panel
                bank_ready = unoverwritten and bank[panel] not in occupied
                if skip_capture == "copy" and not held and bank_ready:
                    if pending + (not capture_slot) <= staging:
                        add_transition((*prefix, False, True), state, actions + [("capture_read", panel)])
                if tick >= earliest:
                    if held and not do_write:
                        # The late register read and residual write use
                        # the same staging output selector.
                        add_transition((*prefix, True, False), state, actions + [("late_saved", panel)])
                    elif not keep and bank_ready:
                        add_transition((*prefix, True, False), state, actions + [("late_skip", panel)])
        layers.append(next_layer)
        origins = next_origins
    else:
        if branch_tick is not None:
            return {state for index, state in enumerate(boundary) if successful_origins & (1 << index)}
        if deadline is not None:
            return dict(**configuration, feasible=False)
        raise ValueError("modeled cohort failed to finish within the bound")
    sizes = Counter(output)
    if placement is not None:
        sizes = dict(enumerate(placement.words))
    elif not alias:
        sizes.update(bank)
    outstanding = 0
    peak_projection = 0
    completed_at = {}
    for tick, actions in enumerate(events):
        outstanding += arrivals.count(tick)
        peak_projection = max(peak_projection, outstanding)
        for action, index in actions:
            if action == "read":
                outstanding -= 1
            if action == "write" and index % PANELS == PANELS - 1:
                completed_at[index // PANELS] = tick + 1
    if outstanding:
        raise ValueError("unconsumed projection")
    if peak_projection > queue_limit:
        raise ValueError("projection buffering exceeds the cap")
    return dict(**configuration, feasible=True, ticks=len(events),
                peak_projection_words=peak_projection,
                per_bank_bytes=[sizes[i] * WORD for i in range(banks)],
                pending_vector_bytes=staging * WORD, row_ready_ticks=completed_at,
                events=events)


def panel_arrays(archive, source):
    """Use the verified native BF16 operands and declared rounded receiver."""
    sha = digest(archive / source["arrays"])
    if sha != source["arrays_sha256"]:
        raise ValueError("capture checksum mismatch")
    with np.load(archive / source["arrays"], allow_pickle=False) as arrays:
        skip = arrays["skip_rows"]
        projection = arrays["native_projection_rows"]
        gate = arrays["gate"].reshape(-1, PANELS * LANES)
    if gate.shape[0] != 1 or skip.shape != projection.shape:
        raise ValueError("expected one image and matched skip/projection rows")
    shape = (-1, PANELS, LANES)
    return skip.reshape(shape), projection.reshape(shape), gate.reshape(PANELS, LANES)


def audit_values(archive, report, plan):
    """Replay the last-read placement for all paired captured rows."""
    checksum = Counter()
    for source in report["calls"]:
        skip, projection, gate = panel_arrays(archive, source)
        receiver = round_bf16(skip + round_bf16(projection * gate))
        if len(skip) % ROWS:
            raise ValueError("cohorts must cover complete captured pairs")
        for start in range(0, len(skip), ROWS):
            stop = start + ROWS
            original = skip[start:stop].reshape(-1, LANES)
            projection_view = projection[start:stop].reshape(-1, LANES)
            target = original.copy() if plan["alias"] else np.empty_like(original)
            pending = {}
            retired = {}
            for actions in plan["events"]:
                for action, index in actions:
                    if action == "read":
                        operand = target[index] if plan["alias"] else original[index]
                        product = round_bf16(projection_view[index] * gate[index % PANELS])
                        pending[index] = round_bf16(operand + product)
                    elif action == "write":
                        target[index] = pending.pop(index)
                    else:
                        retired[index] = target[index].copy()
            expected = receiver[start:stop].reshape(-1, LANES)
            if set(retired) != set(range(len(expected))):
                raise ValueError("incomplete downstream row reads")
            actual = np.stack([retired[i] for i in range(len(expected))])
            if pending or actual.tobytes() != expected.tobytes():
                raise ValueError("changed BF16 value or unpublished residual")
            checksum["rows"] += ROWS
            checksum["checked_values"] += actual.size
    return dict(checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    archive_report = args.archive / "report.json.gz"
    archived_source = args.archive / "installed_sana_transformer.py"
    source = archived_source.read_text()
    if not (source.index("norm_hidden_states = self.norm2(hidden_states)")
            < source.index("ff_output = self.ff(norm_hidden_states)")
            < source.index("hidden_states = hidden_states + gate_mlp * ff_output")):
        raise ValueError("captured residual dependencies changed")
    with gzip.open(archive_report, "rt") as file:
        report = json.load(file)
    plans = []
    for banks in (1, 2):
        stripes = ("same",) if banks == 1 else ("same", "panel", "stream")
        layouts = [(True, (name, name, 0)) for name in stripes]
        layouts.extend((False, (incoming, outgoing, phase))
                       for incoming in stripes for outgoing in stripes
                       for phase in range(banks))
        for alias, stripes_pair in layouts:
            for interval in (1, 2):
                for drain in (False, True):
                    for staging in (1, 2):
                        for queue_limit in (2, ROWS * PANELS):
                            plans.append(calendars(banks, stripes_pair, alias, interval,
                                                   drain, staging, queue_limit))
    sample = [p for p in plans if p["feasible"] and p["drains"]
              and p["input_striping"] == p["output_striping"] == "stream"
              and p["output_phase"] == 0 and p["queue_limit"] == ROWS * PANELS
              and p["interval"] == p["stages"] == 1]
    verification = [audit_values(args.archive, report, p) for p in sample]
    if len(verification) != 2 or verification[0] != verification[1]:
        raise ValueError("alias and separate placement coverage must match")
    provenance = source_provenance(ROOT, (Path(__file__).name, "array_evidence_audit.py"))
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "result.json", dict(status="complete", **provenance,
                archive_sha256=digest(archive_report), graph_source_sha256=digest(archived_source),
                arithmetic_checks_by_layout=verification, plans=plans))


if __name__ == "__main__":
    main()
