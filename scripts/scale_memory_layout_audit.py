"""Independent physical ownership replay; imports no layout or writer code."""

from collections import Counter, deque
from math import ceil


def addresses(configuration):
    cells, layout = configuration["cells"], configuration["layout"]
    assert cells >= 1 and layout in ("inline", "planar", "swizzled")
    physical = {}
    for cell in range(cells):
        for lane in range(65):
            word = cell * 65 + lane
            if layout == "inline":
                location = word
            elif lane < 64:
                location = 64 * cell + lane
            elif layout == "planar":
                location = cells * 64 + cell
            else:
                # Independently express the header permutation in bit fields.
                base = ((64 * cells + 127) // 128) * 128
                block, within = divmod(cell, 128)
                location = (
                    base + block * 128 + (within >> 1) + (64 if not within & 1 else 0)
                )
            physical[word] = location
    reserved = (
        ((64 * cells + 127) // 128 + (cells + 127) // 128) * 128
        if layout == "swizzled"
        else 65 * cells
    )
    assert len(set(physical.values())) == cells * 65
    assert min(physical.values()) >= 0 and max(physical.values()) < reserved
    return physical, reserved


def audit_writes(configuration, contract, result):
    mapping, reserved = addresses(configuration)
    cells = configuration["cells"]
    bus, period, capacity = (
        contract["words_per_phase"],
        contract["producer_period"],
        contract["ingress_cells"],
    )
    assert 64 <= bus <= 128 and min(period, capacity) > 0
    assert contract["policy"] in ("immediate", "deferred")
    ingress = deque()
    next_cell = 0
    staged, written, completed = set(), set(), set()
    pending = None
    producer_stalls = ingress_peak = pending_peak = 0
    for phase, event in enumerate(result["trace"]):
        offered = next_cell < cells and phase >= next_cell * period
        accepted = next_cell if offered and len(ingress) < capacity else None
        producer_stalls += int(offered and accepted is None)
        assert event["accepted"] == accepted
        if accepted is not None:
            ingress.append(accepted)
            next_cell += 1
        ingress_peak = max(ingress_peak, len(ingress))
        start = event["started"]
        if start is not None:
            assert ingress and start == ingress.popleft() and start not in staged
            assert pending is None or contract["policy"] == "deferred"
            staged.add(start)
        entries = event["writes"]
        assert len(entries) <= bus
        logical = [entry[0] for entry in entries]
        assert len(set(logical)) == len(logical) and not written.intersection(logical)
        banks = set()
        for word, physical in entries:
            assert word in mapping and physical == mapping[word]
            bank = physical % 128
            assert bank not in banks
            banks.add(bank)
            cell, lane = divmod(word, 65)
            assert cell in staged
            if lane < 64:
                assert cell == start
        expected_codes = (
            set() if start is None else set(range(start * 65, start * 65 + 64))
        )
        assert {w for w in logical if w % 65 < 64} == expected_codes
        written.update(logical)
        remaining = {cell * 65 + 64 for cell in staged if cell * 65 + 64 not in written}
        assert len(remaining) <= 1
        pending = next(iter(remaining)) if remaining else None
        pending_peak = max(pending_peak, len(remaining))
        assert event["pending"] == pending and event["ingress"] == list(ingress)
        newly_complete = {
            cell
            for cell in staged - completed
            if all(cell * 65 + j in written for j in range(65))
        }
        assert event["completed"] == sorted(newly_complete)
        # A completion at phase t is a readiness promise for phase t+1 only.
        completed.update(newly_complete)
    assert next_cell == cells and len(completed) == cells
    assert written == set(mapping) and not ingress and pending is None
    expected = dict(
        phases=len(result["trace"]),
        writes=len(written),
        producer_stalls=producer_stalls,
        ingress_peak=ingress_peak,
        pending_peak=pending_peak,
        reserved_words=reserved,
        padding_words=reserved - cells * 65,
    )
    for key, value in expected.items():
        assert result[key] == value, key
    return expected


def audit_reads(configuration, result):
    mapping, _ = addresses(configuration)
    first, count = result["first_cell"], configuration["cells"]
    bus = result["words_per_phase"]
    assert 0 <= first < count and 1 <= bus <= 128
    requested = {
        cell * 65 + lane
        for cell in range(first, min(first + 2, count))
        for lane in range(64 if result["cached_scales"] else 65)
    }
    seen = set()
    for phase in result["trace"]:
        assert 0 < len(phase) <= bus
        banks = set()
        for word, physical in phase:
            assert word in requested and word not in seen and physical == mapping[word]
            bank = physical % 128
            assert bank not in banks
            banks.add(bank)
            seen.add(word)
    assert seen == requested
    counts = Counter(mapping[w] % 128 for w in requested)
    lower_bound = max(ceil(len(requested) / bus), max(counts.values()))
    assert len(result["trace"]) >= lower_bound
    assert result["phases"] == len(result["trace"])
    assert result["reads"] == len(requested)
    assert result["simple_lower_bound"] == lower_bound
    return dict(
        phases=result["phases"], reads=len(seen), simple_lower_bound=lower_bound
    )


def audit_cohort(configuration, result):
    """Verify slot admission, next-phase retirement and every staged word."""
    mapping, _ = addresses(configuration)
    cells, slots = configuration["cells"], result["packet_slots"]
    assert slots > 0
    requests = [
        {
            cell * 65 + lane
            for cell in range(first, min(first + 2, cells))
            for lane in range(64 if result["cached_scales"] else 65)
        }
        for first in range(0, cells, 2)
    ]
    seen = [set() for _ in requests]
    resident = deque()
    next_packet = retired = 0
    inflight_peak = staged_peak = 0
    for event in result["trace"]:
        delivered = None
        if resident and seen[resident[0]] == requests[resident[0]]:
            delivered = resident.popleft()
            assert delivered == retired
            retired += 1
        assert event["retired"] == delivered
        admitted = []
        while next_packet < len(requests) and len(resident) < slots:
            admitted.append(next_packet)
            resident.append(next_packet)
            next_packet += 1
        assert event["admitted"] == admitted
        inflight_peak = max(inflight_peak, len(resident))
        assert len(event["reads"]) <= 128
        banks = set()
        for packet, word, physical in event["reads"]:
            assert (
                packet in resident
                and word in requests[packet]
                and word not in seen[packet]
            )
            assert physical == mapping[word] and physical % 128 not in banks
            banks.add(physical % 128)
            seen[packet].add(word)
        staged = sum(len(seen[p]) for p in resident)
        assert event["staged_words"] == staged and staged <= slots * 130
        staged_peak = max(staged_peak, staged)
    assert retired == len(requests) and not resident
    assert all(a == b for a, b in zip(seen, requests))
    loads = Counter(mapping[w] % 128 for packet in requests for w in packet)
    words = sum(len(p) for p in requests)
    expected = dict(
        packet_slots=slots,
        cached_scales=result["cached_scales"],
        packets=len(requests),
        phases=len(result["trace"]),
        reads=words,
        reserved_packet_words=130 * slots,
        inflight_peak=inflight_peak,
        staged_words_peak=staged_peak,
        read_service_lower_bound=max(ceil(words / 128), max(loads.values())),
    )
    assert expected["phases"] >= expected["read_service_lower_bound"] + 1
    assert expected == {k: v for k, v in result.items() if k != "trace"}
    return expected
