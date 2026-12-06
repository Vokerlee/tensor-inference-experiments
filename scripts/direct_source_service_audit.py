"""Independent cycle-step token/port replay for the declared direct cache.

Uses the independent matrix-support request oracle, not the candidate generator
or service model. Tokens identify source words; this is not neural arithmetic.
"""

from collections import defaultdict, deque
import hashlib
import struct

from context_source_replay_audit import expected_requests


def audit(plan, config, result, *, source_cell_padding=0):
    assert type(source_cell_padding) is int and source_cell_padding in (0, 1)
    assert not source_cell_padding or plan["packing"] == 1
    banks, depth = config["banks"], config["source_rows"]
    capacity = config["words"]
    rows = capacity // banks
    assert capacity % banks == 0 and not rows & (rows - 1)
    assert rows <= depth and not depth & (depth - 1)
    source_words = (
        plan["height"]
        * plan["width"]
        * (plan["channels"] // 128)
        * (128 // plan["packing"] + int(plan["packing"] == 2))
    )
    storage_words = source_words + (source_words // 128) * source_cell_padding
    assert storage_words <= banks * depth
    tags = {}
    request_hash, witness = hashlib.sha256(), hashlib.sha256()
    count = headers = probes = reads = fills = hits = deliveries = service = maximum = (
        largest
    ) = 0
    no_cache_steps = 0
    for descriptor, words in expected_requests(plan):
        request_hash.update(struct.pack("<5i", *descriptor, len(words)))
        request_hash.update(struct.pack("<" + "I" * len(words), *words))
        queues = defaultdict(deque)
        for word in words:
            cell, lane = divmod(word, 128)
            physical = cell * (128 + source_cell_padding) + lane
            queues[physical % banks].append(word)
        original_lengths = {bank: len(q) for bank, q in queues.items()}
        no_cache_steps += max(original_lengths.values())
        states = {bank: "probe" for bank in queues}
        fetched = {}
        outcomes = {bank: bytearray() for bank in queues}
        bank_steps = {bank: 0 for bank in queues}
        delivered = set()
        tick = 0
        while states:
            # At most one operation per active cache bank and phase. A fetch
            # uses only that bank's separate source port and retained register.
            used_cache = set()
            used_source = set()
            used_delivery = set()
            for bank in list(states):
                word = queues[bank][0]
                cell, lane = divmod(word, 128)
                physical = cell * (128 + source_cell_padding) + lane
                source_row = physical // banks
                slot = source_row % rows
                tag = source_row // rows
                key = bank, slot
                state = states[bank]
                finish = False
                if state == "probe":
                    assert bank not in used_cache
                    used_cache.add(bank)
                    probes += 1
                    hit = key in tags and tags[key][0] == tag
                    outcomes[bank].append(int(not hit))
                    if hit:
                        assert tags[key][1] == word
                        assert bank not in fetched
                        hits += 1
                        finish = True
                    else:
                        states[bank] = "fetch"
                elif state == "fetch":
                    assert bank not in used_source and bank not in fetched
                    assert source_row < depth and source_row * banks + bank == physical
                    stored_cell, stored_lane = divmod(
                        physical, 128 + source_cell_padding
                    )
                    assert stored_lane < 128
                    assert stored_cell * 128 + stored_lane == word
                    used_source.add(bank)
                    fetched[bank] = word
                    reads += 1
                    states[bank] = "fill"
                else:
                    assert state == "fill" and bank not in used_cache
                    assert fetched.pop(bank) == word
                    used_cache.add(bank)
                    tags[key] = tag, word
                    fills += 1
                    finish = True
                if finish:
                    assert word not in delivered and bank not in used_delivery
                    delivered.add(word)
                    used_delivery.add(bank)
                    deliveries += 1
                    queues[bank].popleft()
                    if queues[bank]:
                        states[bank] = "probe"
                    else:
                        del states[bank]
                bank_steps[bank] += 1
            assert max(len(used_cache), len(used_source), len(used_delivery)) <= banks
            assert len(tags) <= capacity and len(fetched) <= banks
            tick += 1
        assert not fetched and delivered == set(words)
        for bank in sorted(queues):
            witness.update(
                struct.pack(
                    "<4I", count, bank, original_lengths[bank], bank_steps[bank]
                )
            )
            witness.update(outcomes[bank])
        count += 1
        headers += int(descriptor[3] < 0)
        service += tick
        maximum = max(maximum, tick)
        largest = max(largest, len(words))
    tag_bits = (depth // rows).bit_length() - 1
    expected = dict(
        request_sha256=request_hash.hexdigest(),
        service_witness_sha256=witness.hexdigest(),
        requests=count,
        common_header_requests=headers,
        source_read_words=reads,
        cache_probe_reads=probes,
        cache_fill_writes=fills,
        cache_hit_words=hits,
        delivered_words=deliveries,
        serial_delivery_service_phases=service,
        maximum_request_service_phases=maximum,
        cache_data_bytes=capacity * 2,
        cache_tag_valid_bits=capacity * (tag_bits + 1),
        cache_tag_bits_per_entry=tag_bits,
        cache_tag_valid_bytes=(capacity * (tag_bits + 1) + 7) // 8,
        gather_staging_bytes=2 * largest,
        source_fetch_register_bytes=2 * banks,
        source_capacity_bytes=2 * banks * depth,
        source_payload_bytes=2 * source_words,
        contains_target_cycles_or_energy=False,
    )
    if source_cell_padding:
        expected.update(
            source_cell_padding_words=source_cell_padding,
            source_storage_bytes=2 * storage_words,
            no_cache_source_service_phases=no_cache_steps,
        )
    assert result == expected, {
        k: (result.get(k), v) for k, v in expected.items() if result.get(k) != v
    }
    return dict(
        requests_checked=count,
        word_deliveries_checked=deliveries,
        source_reads_checked=reads,
        service_phases_checked=service,
        service_witness_sha256=witness.hexdigest(),
    )
