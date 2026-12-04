"""Replay reservation invariants without importing the scheduling algorithm.

The separately tested inverse IR defines arithmetic dependencies. The checker
proves only the declared abstract issue/read/write/lane/slot contract, not bank
mapping, physical register ports, source availability or target clock timing.
"""

from collections import Counter
import hashlib
import json

from spatial_inverse_program import InverseProgram, compile_inverse


def audit(result, contract, *, inverse=True, fold_normalization=False):
    epoch = (result["k_groups"] - 1) * (
        contract.weight_setup
        + result["retained_rows"]
        + contract.product_latency
        + contract.partial_latency
        + 1
    ) + contract.weight_setup
    issue_end = output_end = inverse_end = epoch
    checked = 0
    slots = [epoch] * contract.buffers
    lanes, reads = Counter(), Counter()
    digest = hashlib.sha256()
    registers = []
    for row in result["packets"]:
        assert row["issue_begin"] >= issue_end
        assert row["arrival"] >= slots[row["slot"]]
        assert row["slot_available"] == slots[row["slot"]]
        assert (
            row["arrival"]
            == row["issue_begin"] + contract.product_latency + contract.partial_latency
        )
        size, mask = row["size"], row["mask"]
        assert size in (1, 2, 4, 8) and 0 <= mask < 1 << size**2
        active = [i for i in range(size**2) if mask & (1 << i)]
        release = {int(key): value for key, value in row["releases"].items()}
        assert release == {i + 1: row["arrival"] + j + 1 for j, i in enumerate(active)}
        assert row["issue_end"] - row["issue_begin"] == len(active)
        assert row["read_barrier"] == max(release.values(), default=row["arrival"])
        program = (
            compile_inverse(size, mask, fold_normalization)
            if inverse and size > 1
            else InverseProgram(
                size,
                mask,
                (),
                tuple(i + 1 if i in active else 0 for i in range(size**2)),
            )
        )
        ready = {0: 0, **release}
        seen = set()
        if row["operations"]:
            assert min(event[1] for event in row["operations"]) >= inverse_end
        for identity, start, end in row["operations"]:
            assert identity not in seen and size**2 < identity <= size**2 + len(
                program.operations
            )
            op = program.operations[identity - size**2 - 1]
            assert start >= max(ready[abs(op.left)], ready[abs(op.right)])
            assert end == start + contract.inverse_latency
            ready[identity] = end
            lanes[start] += 1
            seen.add(identity)
        assert len(seen) == len(program.operations)
        if row["operations"]:
            inverse_end = max(event[2] for event in row["operations"])
        assert len(row["writes"]) == size**2
        for signal, start in zip(program.outputs, row["writes"], strict=True):
            assert start >= ready[abs(signal)] + 1
            assert start >= row["read_barrier"] and start >= output_end
            output_end = start + 1
        assert output_end == row["end"]
        assert row["register_vectors"] == program.register_upper_bound
        if result["k_groups"] > 1:
            for time in release.values():
                reads[time - contract.partial_latency] += 1
        slots[row["slot"]] = row["end"]
        issue_end = row["issue_end"]
        registers.append(row["register_vectors"])
        digest.update(
            (json.dumps(dict(row, releases=release), sort_keys=True) + "\n").encode()
        )
        checked += 1
    assert max(lanes.values(), default=0) <= contract.inverse_lanes
    assert max(reads.values(), default=0) <= 1
    assert result["schedule_ticks"] == output_end
    assert result["schedule_sha256"] == digest.hexdigest()
    assert result["inverse_register_upper_bound_vectors"] == sum(
        sorted(registers, reverse=True)[: contract.buffers]
    )
    assert result["final_result_writes"] == sum(
        len(row["writes"]) for row in result["packets"]
    )
    return dict(
        checked_packets=checked,
        checked_operations=sum(lanes.values()),
        peak_inverse_issues=max(lanes.values(), default=0),
    )
