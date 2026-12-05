"""Independent physical-word ownership, capacity and service witness audit.

No feeder scheduler/layout/request generator is imported. This checks a legal
finite source/window schedule, not optimality, matmul execution or target clocks.
"""

from collections import Counter, deque
from math import ceil


def windows_for(height, width, channels, tile, packing):
    groups = (channels + 127) // 128
    stride = 128 // packing + int(packing == 2)
    windows = []
    outputs = set()
    for row in range(ceil((height - 2) / tile)):
        for column in range(ceil((width - 2) / tile)):
            y, x = row * tile, column * tile
            pixels = [
                (iy, ix)
                for iy in range(y, y + tile + 2)
                for ix in range(x, x + tile + 2)
                if iy < height and ix < width
            ]
            words = set()
            for iy, ix in pixels:
                for group in range(groups):
                    base = ((iy * width + ix) * groups + group) * stride
                    words.update(range(base, base + stride))
            windows.append(words)
            for iy in range(y, min(y + tile, height - 2)):
                for ix in range(x, min(x + tile, width - 2)):
                    assert (iy, ix) not in outputs
                    outputs.add((iy, ix))
    assert len(outputs) == (height - 2) * (width - 2)
    return windows


def audit(geometry, contract, result):
    """Use plain mappings so the audit cannot accidentally call producer methods."""
    g, c = geometry, contract
    groups = (g["channels"] + 127) // 128
    stride = 128 // g["packing"] + int(g["packing"] == 2)
    cells = g["height"] * g["width"] * groups
    total = cells * stride
    expected = windows_for(
        g["height"], g["width"], g["channels"], g["tile"], g["packing"]
    )
    window_count = len(expected)
    mode = g.get("request_mode", "window")
    if mode != "window":
        split = []
        for index, words in enumerate(expected):
            cell_ids = sorted({word // stride for word in words})
            if g["tile"] == 1:
                for start in range(0, len(cell_ids), g["packing"]):
                    split.append(
                        {
                            cell * stride + lane
                            for cell in cell_ids[start : start + g["packing"]]
                            for lane in range(stride)
                        }
                    )
                continue
            y = (index // ceil((g["width"] - 2) / 2)) * 2
            x = (index % ceil((g["width"] - 2) / 2)) * 2
            # Canonical B coefficients independently define nonzero tap support.
            b = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
            for start in range(0, groups, g["packing"]):
                selected = [
                    cell
                    for cell in cell_ids
                    if start <= cell % groups < start + g["packing"]
                ]
                if mode == "reduction":
                    split.append(
                        {
                            cell * stride + lane
                            for cell in selected
                            for lane in range(stride)
                        }
                    )
                    continue
                for i in range(4):
                    for j in range(4):
                        current = (
                            {cell * stride + stride - 1 for cell in selected}
                            if g["packing"] == 2
                            else set()
                        )
                        for cell in selected:
                            iy, ix = divmod(cell // groups, g["width"])
                            if b[i][iy - y] and b[j][ix - x]:
                                current.update(
                                    cell * stride + lane
                                    for lane in range(128 // g["packing"])
                                )
                        split.append(current)
        expected = split
        if g.get("loop_order", "window") == "channel":
            expected.sort(key=lambda words: (min(words) // stride) % groups)
    feasible = (
        total <= g["banks"] * g["bank_depth"]
        and max(map(len, expected)) <= c["cache_words"]
    )
    assert result["feasible"] == feasible
    if not feasible:
        assert (
            result["source_words"] == total
            and result["source_capacity_words"] == g["banks"] * g["bank_depth"]
        )
        assert (
            result["required_window_words"] == max(map(len, expected))
            and result["cache_capacity_words"] == c["cache_words"]
        )
        return dict(feasible=False, phases_checked=0)
    sram, cache, pinned = {}, set(), Counter()
    ingress, ready = deque(), deque()
    captured = committed = started = consumed = 0
    next_producer = next_sink = 0
    current = None
    counts = dict(
        source_read_words=0,
        source_write_words=0,
        cache_hit_words=0,
        cache_evictions=0,
        metadata_read_words=0,
        metadata_write_words=0,
    )
    peak_cache = peak_input = peak_ready = producer_blocked = 0
    completion = []
    for phase, event in enumerate(result["trace"]):
        assert event["phase"] == phase
        old_sram = set(sram)
        if event["consumed"] is not None:
            index = event["consumed"]
            assert (
                ready
                and ready[0][0] == index
                and ready[0][1] < phase
                and phase >= next_sink
            )
            _, released = ready.popleft()
            for word in expected[index]:
                assert word in cache and pinned[word] > 0
                pinned[word] -= 1
                if pinned[word] == 0:
                    del pinned[word]
            next_sink = phase + c["sink_period"]
            consumed += 1
            completion.append(
                dict(index=index, ready_phase=released, consumed_phase=phase)
            )
        if (
            captured < cells
            and phase >= next_producer
            and len(ingress) == c["input_cells"]
        ):
            producer_blocked += 1
        if event["captured"] is not None:
            assert (
                event["captured"] == captured
                and phase >= next_producer
                and len(ingress) < c["input_cells"]
            )
            ingress.append([captured, 0, phase])
            captured += 1
            next_producer = phase + c["producer_period"]
        peak_input = max(peak_input, len(ingress))
        written_banks = set()
        assert len(event["writes"]) <= c["write_words"]
        for word in event["writes"]:
            assert ingress and ingress[0][2] < phase and 0 <= word < total
            assert word == ingress[0][0] * stride + ingress[0][1] == committed
            address = word % g["banks"], word // g["banks"]
            assert (
                address[0] not in written_banks
                and address[1] < g["bank_depth"]
                and address not in sram
            )
            written_banks.add(address[0])
            sram[address] = word
            ingress[0][1] += 1
            committed += 1
            if ingress[0][1] == stride:
                ingress.popleft()
        if event["started"] is not None:
            assert (
                current is None
                and event["started"] == started
                and len(ready) < c["ready_windows"]
            )
            present = expected[started] & cache
            for word in present:
                pinned[word] += 1
            counts["cache_hit_words"] += len(present)
            current = (started, expected[started] - present)
            started += 1
        evictions = iter(event["evicted"])
        used = set()
        assert len(event["reads"]) <= c["read_words"]
        for word in event["reads"]:
            assert current is not None and word in current[1] and word not in cache
            address = word % g["banks"], word // g["banks"]
            assert address in old_sram and sram[address] == word
            assert address[0] not in used
            if c["port"] == "1rw":
                assert address[0] not in written_banks
            used.add(address[0])
            if len(cache) == c["cache_words"]:
                victim = next(evictions)
                assert victim in cache and victim not in pinned
                cache.remove(victim)
            cache.add(word)
            pinned[word] += 1
            current[1].remove(word)
        assert next(evictions, None) is None
        if event["completed"] is not None:
            assert (
                current is not None
                and current[0] == event["completed"]
                and not current[1]
            )
            assert expected[current[0]].issubset(cache)
            ready.append((current[0], phase))
            current = None
        assert len(cache) <= c["cache_words"] and len(ready) <= c["ready_windows"]
        assert all(word in cache and count > 0 for word, count in pinned.items())
        peak_cache = max(peak_cache, len(cache))
        peak_ready = max(peak_ready, len(ready))
        counts["source_read_words"] += len(event["reads"])
        counts["source_write_words"] += len(event["writes"])
        counts["cache_evictions"] += len(event["evicted"])
        for action in ("read", "write"):
            counts["metadata_" + action + "_words"] += sum(
                g["packing"] == 2 and word % stride == stride - 1
                for word in event[action + "s"]
            )
    assert (
        committed == total
        and captured == cells
        and consumed == started == len(expected)
    )
    assert not ingress and not ready and current is None and not pinned
    assert result["completion"] == completion and result["phases"] == len(
        result["trace"]
    )
    assert all(result[key] == value for key, value in counts.items())
    assert (
        result["peak_cache_words"] == peak_cache
        and result["peak_input_cells"] == peak_input
        and result["peak_ready_windows"] == peak_ready
    )
    assert result["source_words"] == total and result["source_sram_bytes"] == total * 2
    assert result["windows"] == window_count and result["output_points"] == (
        g["height"] - 2
    ) * (g["width"] - 2)
    assert result.get("work_items", window_count) == len(expected)
    assert result["source_capacity_bytes"] == g["banks"] * g["bank_depth"] * 2
    assert result["producer_backpressure_phases"] == producer_blocked
    return dict(
        feasible=True,
        phases_checked=len(result["trace"]),
        sram_words_written=committed,
        source_words_read=counts["source_read_words"],
        windows_checked=consumed,
    )
