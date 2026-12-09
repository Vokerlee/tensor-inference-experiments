"""Independently replay saved-geometry and explicit row-strip payload totals."""

import argparse
import gzip
import hashlib
import json
from math import prod
from pathlib import Path


def strips(rows: int, maximum: int) -> list[int]:
    return [min(maximum, rows - start) for start in range(0, rows, maximum)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    assert report["status"] == "complete"
    sources = {}
    for path, digest in report["input_sha256"].items():
        raw = (args.repository / path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        sources[path] = json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)
    counts = 0
    for scenario in report["outputs"]:
        source = sources[scenario["source"]]
        if "denoiser" in source:
            expected = [{"name": row["name"],
                         "shape": {"rows": prod(row["input_shape"][:-1]),
                                   "contraction": row["input_shape"][-1],
                                   "columns": row["output_shape"][-1]}}
                        for row in source["denoiser"]["linear_calls"]]
        else:
            shape_record = next(row for row in source["records"]
                                if scenario["key"] == f"ltx-{row['frames']}x{row['height']}x{row['width']}-g{row['guidance_batch']}")
            expected = []
            for name, shape in shape_record["example_shapes"].items():
                expected.extend({"name": f"{name}.{index}",
                                 "shape": {"rows": shape["M"], "contraction": shape["K"], "columns": shape["N"]}}
                                for index in range(shape_record["projection_counts"][name]))
        assert expected == scenario["linears"]
        assert len(expected) == len(scenario["records"])
        width, requests = scenario["operand_bytes"], scenario["requests"]
        for original, row in zip(expected, scenario["records"], strict=True):
            assert original == {key: row[key] for key in ("name", "shape")}
            m, k, n = (original["shape"][name] for name in ("rows", "contraction", "columns"))
            logical, panel = row["logical"], row["panel"]
            w, data = k * n * width, m * k * width + m * n * 4
            assert logical == {"weight_bytes_per_call": w, "unshared_bytes_per_call": data,
                               "separate_bytes": requests * (w + data), "pooled_bytes": w + requests * data,
                               "saved_bytes": (requests - 1) * w}
            kt = {1: 256, 2: 128}[width]
            weight_tile = kt * 128 * width
            maximum = min((report["argument_bytes"] - weight_tile) // 256,
                          report["result_bytes"] // 512)
            assert maximum == panel["row_capacity"] == 4096
            assert weight_tile + maximum * 256 <= report["argument_bytes"]
            assert maximum * 512 <= report["result_bytes"] < (maximum + 1) * 512
            original_strips = strips(m, maximum) * requests
            combined_strips = strips(m * requests, maximum)
            tiles = len(strips(k, kt)) * len(strips(n, 128))
            separate_w = len(original_strips) * tiles * weight_tile
            pooled_w = len(combined_strips) * tiles * weight_tile
            assert sum(original_strips) == sum(combined_strips) == m * requests
            assert panel == {"k_tile": kt, "n_tile": 128, "weight_tile_bytes": weight_tile,
                             "row_capacity": maximum, "matrix_tiles": tiles,
                             "separate_cohorts": len(original_strips), "pooled_cohorts": len(combined_strips),
                             "weight_separate_bytes": separate_w, "weight_pooled_bytes": pooled_w,
                             "lhs_bytes": m * requests * tiles * 256,
                             "fp32_return_bytes": m * requests * tiles * 512,
                             "separate_bytes": separate_w + m * requests * tiles * 768,
                             "pooled_bytes": pooled_w + m * requests * tiles * 768,
                             "saved_bytes": separate_w - pooled_w}
            counts += 1
        for field in ("logical", "panel"):
            total = {key: sum(row[field][key] for row in scenario["records"])
                     for key in ("separate_bytes", "pooled_bytes", "saved_bytes")}
            total["saved_fraction"] = total["saved_bytes"] / total["separate_bytes"]
            assert scenario[field] == total
        small = [row for row in scenario["records"] if row["shape"]["rows"] <= 4]
        small_weights = sum(row["logical"]["weight_bytes_per_call"] for row in small)
        total_weights = sum(row["logical"]["weight_bytes_per_call"] for row in scenario["records"])
        small_macs = sum(prod(row["shape"].values()) for row in small)
        assert scenario["small_m"] == {
            "calls": len(small), "weight_bytes": small_weights,
            "weight_fraction_of_linears": small_weights / total_weights,
            "macs": small_macs, "mac_fraction_of_denoiser": small_macs / scenario["matrix_convolution_macs"]}
    print(json.dumps({"status": "complete", "scenarios": len(report["outputs"]),
                      "linear_ledgers": counts, "input_profiles": len(sources),
                      "scope": report["scope"]}))


if __name__ == "__main__":
    main()
