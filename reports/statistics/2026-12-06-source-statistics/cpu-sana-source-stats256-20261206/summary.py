"""Check diagnostic coverage and summarize current source statistics, not energy."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    runs = []
    for path in args.source:
        report = json.loads(path.read_text())
        assert report["status"] == "complete"
        rows = []
        for case in report["cases"][1:]:
            for layer in case["layers"]:
                x = layer["input_statistics"]
                b, c, h, w = layer["input_shape"]
                n = layer["output_shape"][1]
                assert x["values"] == b * c * h * w
                assert x["numerical_input"]["shape"] == layer["input_shape"]
                assert x["negative_values"] + x["zero_values"] <= x["values"]
                assert x["sum_abs"] ** 2 <= x["values"] * x["sum_squared"] * (1 + 1e-14)
                spread = Counter()
                trim = Counter()
                shift = active = changed = 0
                seen = []
                normrows = 0
                for batch in layer["source_batches"]:
                    locations = batch["locations_yx"]
                    seen.extend(map(tuple, locations))
                    m = 4 * len(locations)
                    stripes = batch["stripes"]
                    if case["mode"] == "raw-post8":
                        assert not stripes
                        continue
                    assert len(stripes) == (c + 255) // 256
                    assert (
                        batch["grid_statistics"]["source_original_values"]
                        == len(locations) * c * 36
                    )
                    for stripe in stripes:
                        r = stripe["statistics"]["reconciliation"]
                        s = stripe["statistics"]["normalization"]
                        assert sum(r["scale_spread_histogram"].values()) == m
                        assert (
                            sum(s["common_shift_histogram"].values())
                            == s["rows"]
                            == 16 * m
                        )
                        assert s["input_code_values"] == 16 * m * 256
                        spread.update(r["scale_spread_histogram"])
                        trim.update(s["common_shift_histogram"])
                        normrows += s["rows"]
                        shift += r["source_positions_requiring_right_shift"]
                        active += r["active_scale_cells"]
                        changed += r["source_values_changed_by_alignment"]
                assert seen == [(y, z) for y in range(0, h, 4) for z in range(0, w, 4)]
                if case["mode"] == "producer-pre8":
                    assert (
                        normrows * (n // 128)
                        == layer["work"]["merged_coordinate_vectors"]
                    )
                rows.append(
                    dict(
                        mode=case["mode"],
                        layer=layer["layer"],
                        input_shape=layer["input_shape"],
                        minimum=x["minimum"],
                        maximum=x["maximum"],
                        rms=(x["sum_squared"] / x["values"]) ** 0.5,
                        negative_fraction=x["negative_values"] / x["values"],
                        zero_fraction=x["zero_values"] / x["values"],
                        scale_spread_histogram=dict(
                            sorted(spread.items(), key=lambda x: int(x[0]))
                        ),
                        common_removed_bit_histogram=dict(
                            sorted(trim.items(), key=lambda x: int(x[0]))
                        ),
                        source_cells_requiring_right_shift=shift,
                        active_source_cells=active,
                        source_values_changed_by_alignment=changed,
                    )
                )
        repo = path.resolve().parents[2]
        runs.append(dict(source=str(path.resolve().relative_to(repo)), rows=rows))
    result = dict(
        runs=runs,
        limitations=[
            "Structural coverage checks, not independent activation reconstruction. Source histograms are recorded once per K-group/batch, excluding repeated output-panel visits; this is not free hardware reuse. Moments and FP64 reconciliation diagnostics are offline observations."
        ],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for r in runs:
        print(r["source"])
        for x in r["rows"]:
            if x["mode"] == "producer-pre8":
                print(
                    x["layer"],
                    x["minimum"],
                    x["maximum"],
                    x["scale_spread_histogram"],
                    x["source_cells_requiring_right_shift"],
                    x["common_removed_bit_histogram"],
                )


if __name__ == "__main__":
    main()
