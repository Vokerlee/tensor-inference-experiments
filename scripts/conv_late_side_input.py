"""Exact shared-prepare prefix plans for a hidden receiver label."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from conv_composed_service import recipe


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-late-side-input-20261216/protocol.json"
MODES = ("direct", "winograd_external", "winograd_local")


def load(protocol):
    documents = {}
    for location, digest in protocol["inputs"].items():
        raw = (ROOT / location).read_bytes()
        assert sha256(raw).hexdigest() == digest
        key = Path(location).parent.name
        if location.endswith("protocol.json"):
            documents[key] = json.loads(raw)
        else:
            with zipfile.ZipFile(BytesIO(raw)) as archive:
                member = "audit.json" if key.endswith("receiver-choice") else "schedule.json"
                documents[key] = json.loads(archive.read(member))
    return documents


def prefix_dp(readiness, duration):
    tiles = len(readiness)
    states = {(0, 0): (0, ())}
    for direct, winograd in product(range(tiles + 1), repeat=2):
        if direct == winograd == 0:
            continue
        options = []
        if direct:
            end, order = states[direct - 1, winograd]
            options.append((max(end, readiness[direct - 1]) + duration[0], order + (0,)))
        if winograd:
            end, order = states[direct, winograd - 1]
            options.append((max(end, readiness[winograd - 1]) + duration[1], order + (1,)))
        states[direct, winograd] = min(options)
    return states


def finish(readiness, stages, label_time, prefills):
    timeline = {}
    free = Counter({"link": label_time})
    order = sorted(product(range(len(readiness)), range(len(stages))),
                   key=lambda position: (sum(position), position[1]))
    for tile, phase in order:
        earliest = max(readiness[tile], label_time) if not phase else timeline[tile, phase - 1]
        resource, duration = stages[phase]
        if phase == 0 and tile < prefills:
            end = label_time
        elif duration:
            end = max(earliest, free[resource]) + duration
            free[resource] = end
        else:
            end = earliest
        timeline[tile, phase] = end
    return max(timeline[tile, len(stages) - 1] for tile in range(len(readiness)))


def stage_capacity(case, model_protocol):
    size, channels, _, _, width, engine, transform, vector = case["condition"]
    chunks = channels // model_protocol["values_per_word"]
    definitions = [recipe(channels, chunks, width, engine, transform, vector, mode)
                   for mode in MODES]
    direct, _, local = case["paths"]
    stationary = (direct["resident_rhs_bytes"] + local["resident_rhs_bytes"]
                  + size * size * channels * 4)
    scratch = 16 * channels * 4 * 2
    tiles = len(case["ready"])
    for mode, (issues, _) in zip(MODES, definitions, strict=True):
        capture = scratch // 2 if mode == "direct" else scratch
        argument = stationary + tiles * (256 * issues + capture)
        result = tiles * {"direct": 2048, "winograd_external": 8192, "winograd_local": 10240}[mode]
        assert argument <= model_protocol["argument_bytes"]
        assert result <= model_protocol["result_bytes"]
    return definitions, stationary + scratch


def solve(case, protocol, model_protocol):
    ready = case["ready"]
    definitions, reserve = stage_capacity(case, model_protocol)
    tile_count = len(ready)
    direct, _, local = definitions
    duration = direct[1][0][1], local[1][0][1]
    bytes_per_tile = 256 * direct[0], 256 * local[0]
    dp = prefix_dp(ready, duration)
    rows = []
    for wait in protocol["receiver_wait_slots"]:
        release = ready[0] + wait
        paths = [[finish(ready, stages, release, k) for k in range(tile_count + 1)]
                 for _, stages in definitions]
        wait_finish = (paths[0][0], min(paths[1][0], paths[2][0]))
        candidates = []
        for (used_direct, used_winograd), (pre_done, order) in dp.items():
            operand = used_direct * bytes_per_tile[0] + used_winograd * bytes_per_tile[1]
            if pre_done > release or reserve + operand > model_protocol["argument_bytes"]:
                continue
            lost = (used_winograd * duration[1], used_direct * duration[0])
            finishes = (paths[0][used_direct],
                        min(paths[1][used_winograd], paths[2][used_winograd]))
            key = (max(finishes), sum(finishes), max(lost), sum(lost), operand,
                   (used_direct, used_winograd))
            candidates.append((key, dict(finishes=finishes, discarded=lost,
                                         prefix=(used_direct, used_winograd),
                                         order=order, prepare_end=pre_done, bytes=operand)))
        oracle = tuple(min(data["finishes"][mode] for _, data in candidates) for mode in range(2))
        for waste_cap, operand_cap in product(protocol["discarded_prepare_limits"],
                                              protocol["prepared_operand_limits"]):
            _, optimum = min((key, data) for key, data in candidates
                             if key[2] <= waste_cap and key[4] <= operand_cap)
            rows.append(dict(wait=wait, label=release, max_discarded=waste_cap, operand_cap=operand_cap,
                             wait_finish=wait_finish, oracle=oracle, **optimum))
    return dict(condition=case["condition"], source_ready=ready, prepare_duration=duration,
                prepared_bytes=bytes_per_tile, conservative_base_bytes=reserve, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    documents = load(protocol)
    witness = documents["2026-12-16-conv-receiver-choice"]["witnesses"]["dense_side_input_disjoint"]
    labels = witness["endpoints"]
    assert [endpoint["allowed"] for endpoint in labels] == [[0], [1]]
    settings = documents["2026-12-16-conv-composed-service"]["cases"]
    model_protocol = documents["conv-composed-service-20261216"]
    cases = [solve(case, protocol, model_protocol) for case in settings
             if case["condition"][0] == witness["numeric"]["size"]]
    result = dict(protocol_sha256=sha256(raw).hexdigest(), dense_witness=witness, cases=cases)
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.dumps(result, separators=(",", ":")).encode() + b"\n"
    (args.output / "schedules.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(f"Evaluated {len(cases)} service settings for the hidden receiver input", flush=True)


if __name__ == "__main__":
    main()
