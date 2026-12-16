"""Compose exact receiving MSE with fixed convolution service menus."""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import zipfile

from lowbit_convolution_vector_contract import BT, im2col, quantize, transform, winograd


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-receiver-choice-20261216/protocol.json"
OBSERVATIONS = ("none", "phase", "receiver", "both")
ARITHMETIC = ("im2col", "winograd")


def load_inputs(protocol):
    tiles = settings = source = None
    for name, digest in protocol["inputs"].items():
        raw = (ROOT / name).read_bytes()
        assert sha256(raw).hexdigest() == digest
        if name.endswith("protocol.json"):
            source = tuple(map(F, json.loads(raw)["source_row"]))
            continue
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            if "cases.jsonl" in archive.namelist():
                tiles = [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]
            else:
                settings = json.loads(archive.read("schedule.json"))["cases"]
    assert tiles is not None and settings is not None and source is not None
    return tiles, settings, source


def periodic_tile(source, offset):
    row = tuple(source[(offset + column) % 4] for column in range(4))
    return (row,) * 4


def evaluate_phase(size, phase, receivers, record, source):
    lam, mu = F(record["lambda"]), F(record["mu"])
    weights = tuple(tuple(a * b for b in (lam, 1, lam)) for a in (mu, 1, mu))
    zero_tile = tuple(map(F, record["reference"]))
    bias_knee = -zero_tile[1]
    result = []
    cells = []
    source_values = [source[(phase + x) % 4] for x in range(size)]
    for y, x in product(range(0, size - 2, 2), repeat=2):
        tile = periodic_tile(source, phase + x)
        high = im2col(tile, weights)
        source_low = quantize(tile, record["format"], 1)
        quantized = quantize(transform(BT, tile), record["format"], 2)
        direct = im2col(source_low, weights)
        transformed = winograd(quantized, weights)
        assert direct == winograd(transform(BT, source_low), weights)
        if (phase + x) % 4 == 0:
            assert high == zero_tile
            assert direct == tuple(map(F, record["outputs"]["im2col"]))
            assert transformed == tuple(map(F, record["outputs"]["winograd"]))
        for index, values in enumerate(zip(high, direct, transformed, strict=True)):
            cells.append((x + index % 2, values))
    for receiver in receivers:
        if receiver == "first_left_active":
            selected = [values for x, values in cells if x == 0]
        elif receiver == "first_right_knee":
            selected = [values for x, values in cells if x == 1]
        else:
            selected = [values for _, values in cells]
        bias = bias_knee if receiver.endswith("_knee") else F(1)
        error = [F(0), F(0)]
        for reference, direct, transformed in selected:
            high = max(F(0), reference + bias)
            error[0] += (max(F(0), direct + bias) - high) ** 2
            error[1] += (max(F(0), transformed + bias) - high) ** 2
        mse = [value / len(selected) for value in error]
        result.append(dict(
            receiver=receiver, phase=phase, mse=list(map(str, mse)),
            source_histogram=sorted((str(value), count * size)
                                    for value, count in Counter(source_values).items()),
        ))
    return result


def eligibility(errors, budget):
    return sum(1 << index for index, value in enumerate(errors) if F(value) <= budget)


def view(level, phase, receiver):
    if level == "none":
        return ()
    if level == "phase":
        return (phase,)
    if level == "receiver":
        return (receiver,)
    return phase, receiver


def collapse(rows, budget):
    masks = {level: {} for level in OBSERVATIONS}
    true_masks = {}
    for row in rows:
        phase, receiver = row["phase"], row["receiver"]
        allowed = eligibility(row["mse"], budget)
        true_masks[phase, receiver] = allowed
        for level in OBSERVATIONS:
            token = view(level, phase, receiver)
            masks[level][token] = masks[level].get(token, 3) & allowed
    return true_masks, masks


def fastest(paths, mask):
    return min((path["last"], path["mode"]) for i, path in enumerate(paths)
               if mask & (1 if i == 0 else 2)) if mask else None


def collect(results, settings, protocol):
    by_size = {}
    for setting in settings:
        assert all(path["fits"] for path in setting["paths"])
        by_size.setdefault(setting["condition"][0], []).append(setting)
    counters = Counter()
    witnesses = {}
    for case in results:
        size = case["size"]
        for budget_string in protocol["mse_budgets"]:
            full, observed = collapse(case["rows"], F(budget_string))
            if all(full.values()) and observed["none"][()] == 0:
                counters["disjoint_numeric_classes"] += 1
            if size == 8 and any(
                    full[a, recv] and full[b, recv] and not full[a, recv] & full[b, recv]
                    for recv in protocol["receivers"] for a, b in combinations(protocol["phases"], 2)):
                counters["disjoint_equal_histogram_classes"] += 1
            for setting in by_size[size]:
                paths = setting["paths"]
                service = {mask: fastest(paths, mask) for mask in range(4)}
                service_mode = service[3][1]
                for (phase, receiver), allowed in full.items():
                    counters["decisions"] += 1
                    if not allowed & (1 if service_mode == "direct" else 2):
                        counters["service_only_violation"] += 1
                    for level, masks in observed.items():
                        safe = masks[view(level, phase, receiver)]
                        selected = service[safe]
                        if selected is not None:
                            counters[f"{level}/admitted"] += 1
                            if selected == service[allowed]:
                                counters[f"{level}/matches_full"] += 1
                            else:
                                counters[f"{level}/excess_slots"] += selected[0] - service[allowed][0]
                        elif allowed:
                            counters[f"{level}/missed_feasible"] += 1
                    if allowed and service[allowed][1] != service_mode:
                        counters["full_changes_service_winner"] += 1
                        if "winner_changes" not in witnesses:
                            witnesses["winner_changes"] = dict(
                                case={k: v for k, v in case.items() if k != "rows"},
                                budget=budget_string, condition=setting["condition"],
                                phase=phase, receiver=receiver, paths=service,
                            )
    return dict(counts=dict(sorted(counters.items())), witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    tiles, settings, source = load_inputs(protocol)
    results = []
    for size, record in product(protocol["sizes"], tiles):
        rows = [row for phase in protocol["phases"]
                for row in evaluate_phase(size, phase, protocol["receivers"], record, source)]
        results.append(dict(size=size, format=record["format"], **{
            "lambda": record["lambda"], "mu": record["mu"],
        }, rows=rows))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "numeric.json").write_text(json.dumps({
        "protocol_sha256": sha256(raw).hexdigest(), "classes": results,
    }, separators=(",", ":")) + "\n")
    summary = collect(results, settings, protocol)
    (args.output / "choices.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
