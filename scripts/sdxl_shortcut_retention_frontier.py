"""Price exact delayed and precomputed shortcut representations from a native graph."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (ROOT / "reports/statistics/2026-12-01-decoder-source-consumers"
           / "sdxl-source-consumers-options-20261201.json.gz")
WORD = 2
PANEL = 128
MIB = 1024**2
TILE = 1024
WEIGHT_BLOCK = 32 * 1024


def ceil_div(x, y):
    return -(-x // y)


def storage_ids(operands):
    return {entry["storage"] for entry in operands}


def shortcuts(record):
    events = record["events"]
    for call in record["calls"]:
        if not call["name"].endswith("conv_shortcut"):
            continue
        projection = events[call["start_event"]]
        source, weight = projection["inputs"][:2]
        output, = projection["outputs"]
        consumers = [
            event for event in events
            if not event["alias_only"] and source["storage"] in storage_ids(event["inputs"])
        ]
        norm, matrix = consumers
        assert norm["operation"] == "aten.group_norm.default" and matrix == projection
        assert norm["id"] < projection["id"] and not any(event["mutable"] for event in consumers)
        join, = (event for event in events[projection["id"] + 1:]
                 if not event["alias_only"] and output["storage"] in storage_ids(event["inputs"]))
        assert join["operation"] == "aten.add.Tensor" and len(join["inputs"]) == 2
        assert source["dtype"] == output["dtype"] == "torch.bfloat16"
        batch, channels, height, width = source["shape"]
        out_channels, inner, kh, kw = weight["shape"]
        assert batch == 1 and (inner, kh, kw) == (channels, 1, 1)
        assert output["shape"] == [1, out_channels, height, width]
        assert source["logical_bytes"] == height * width * channels * WORD
        assert output["logical_bytes"] == height * width * out_channels * WORD
        assert channels % PANEL == out_channels % PANEL == height * width % TILE == 0
        yield dict(name=call["name"], events=[norm["id"], projection["id"], join["id"]],
                   source_storage=source["storage"], output_storage=output["storage"],
                   rows=height * width, k=channels, n=out_channels,
                   source_bytes=source["logical_bytes"], projected_bytes=output["logical_bytes"])


@dataclass(frozen=True)
class Profile:
    dma: int
    vector: int
    argument: int
    # Extra fan-out read bandwidth, evaluated at the same local storage budget.
    dedicated: int = 0


def phase(rows, blocks, exact, retained, main_argument, profile, early):
    """Resource service for a phase. The elapsed floor allows arbitrary overlap."""
    programming = blocks * WEIGHT_BLOCK if rows else 0
    lhs = rows * blocks * PANEL * WORD
    if early:
        # The normalizer's last read fans out to the packer. Staging and each
        # subsequent array argument read still use the operand paths.
        external = (rows - retained) * exact
        primary_arg = main_argument + programming + (0 if profile.dedicated else lhs)
        side_arg = lhs if profile.dedicated else 0
    else:
        external = (rows - retained) * exact
        primary_arg = programming + lhs
        side_arg = 0
    return dict(dma=ceil_div(external, profile.dma),
                array=rows * blocks + ceil_div(programming, profile.argument),
                argument=max(ceil_div(primary_arg, profile.argument),
                             ceil_div(side_arg, profile.dedicated) if side_arg else 0),
                backing_bytes=external)


def estimate(cut, retained_bytes, profile, main_slack):
    """Find the best static split under a retained-capacity and phase model."""
    raw, result = cut["k"] * WORD, cut["n"] * WORD
    blocks = cut["k"] * cut["n"] // PANEL**2
    # All rows pass through the same normalization read. It would happen
    # anyway, so it counts only as an argument-port competitor in phase one.
    norm_arg = TILE * raw
    # Candidate rows are chosen by index. Only the counts affect the
    # optimistic service. There is no data-dependent choice.
    best = {}
    endpoints = {}
    for projected in range(TILE + 1):
        late = TILE - projected
        max_resident = min(projected, retained_bytes // result)
        for kept_projection in range(max_resident + 1):
            kept_raw = min(late, (retained_bytes - kept_projection * result) // raw)
            early_phase = phase(projected, blocks, result, kept_projection, norm_arg, profile, True)
            late_phase = phase(late, blocks, raw, kept_raw, 0, profile, False)
            # The join reads each spilled early result and receives all BF16
            # panels. Its common vector work is included for all placements.
            late_phase["backing_bytes"] += early_phase["backing_bytes"]
            late_phase["dma"] = ceil_div(late_phase["backing_bytes"], profile.dma)
            # Resident exact operands are read on the normal argument path;
            # resident projected rows are read on the result/epilogue path.
            # The epilogue owns one panel per tick.
            common_join = TILE * (cut["n"] // PANEL)
            early_returns = projected * (cut["n"] // PANEL) * PANEL * 4
            late_returns = late * (cut["n"] // PANEL) * PANEL * 4
            early_bound = max(early_phase["dma"], early_phase["array"], early_phase["argument"],
                              ceil_div(early_returns, profile.vector), main_slack)
            late_bound = max(late_phase["dma"], late_phase["array"], late_phase["argument"],
                             ceil_div(late_returns, profile.vector), common_join)
            ticks = early_bound + late_bound
            traffic = early_phase["backing_bytes"] + late_phase["backing_bytes"]
            live = kept_projection * result + kept_raw * raw
            row = dict(ticks=ticks, writes_and_reads=traffic, resident_bytes=live, early=projected,
                       projected_resident=kept_projection, raw_resident=kept_raw,
                       phases=[early_phase, late_phase])
            key = ticks, traffic, live, projected, kept_projection
            if "static_split" not in best or key < best["static_split"][0]:
                best["static_split"] = key, row
            if projected in (0, TILE):
                label = "late" if projected == 0 else "early"
                if label not in endpoints or key < endpoints[label][0]:
                    endpoints[label] = key, row
    return {label: row for label, (_, row) in (best | endpoints).items()}


def run():
    record = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    assert record["geometry_reference"]["all_convolution_calls_match"]
    cuts = list(shortcuts(record))
    assert len(cuts) == 2
    for cut in cuts:
        assert cut["k"] == 2 * cut["n"]
        rates = [Profile(32, 128, 256), Profile(128, 256, 256), Profile(32, 128, 256, 256)]
        caps = (0, TILE * cut["n"] * WORD // 4, TILE * cut["n"] * WORD)
        cut["globally_resident_rows_upper_bound"] = 64 * MIB // (cut["n"] * WORD)
        cut["cases"] = []
        for profile in rates:
            for cap in caps:
                for slack in (0, 2048):
                    alternatives = estimate(cut, cap, profile, slack)
                    assert alternatives["static_split"]["ticks"] <= min(
                        alternatives[mode]["ticks"] for mode in ("early", "late"))
                    if cap == 0:
                        assert alternatives["late"]["writes_and_reads"] == TILE * cut["k"] * WORD
                        assert alternatives["early"]["writes_and_reads"] == TILE * cut["k"] * WORD
                    cut["cases"].append(dict(
                        ports=vars(profile), retained_bytes=cap, slack=slack, **alternatives))
    return dict(archive_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(), tile=TILE, cuts=cuts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for cut in result["cuts"]:
        for case in cut["cases"]:
            print(cut["name"], case["ports"], case["retained_bytes"], case["slack"],
                  [case[k]["ticks"] for k in ("late", "early", "static_split")],
                  case["static_split"]["early"], case["static_split"]["writes_and_reads"])


if __name__ == "__main__":
    main()
