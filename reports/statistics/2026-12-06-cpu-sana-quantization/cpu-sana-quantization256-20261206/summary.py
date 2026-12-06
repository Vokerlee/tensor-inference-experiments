"""Summarize correlated crop runs separately; MACs are not energy shares."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for path in args.source:
        r = json.loads(path.read_text())
        assert r["status"] == "complete"
        raw, producer = r["cases"][1:]
        assert (raw["mode"], producer["mode"]) == ("raw-post8", "producer-pre8")
        repo = path.resolve().parents[2]
        ref = json.loads((repo / r["reference_report"]).read_text())
        convs = ref["repeats"][0]["convolutions"]
        names = set(r["selected_layers"])
        selected = sum(c["dense_macs"] for c in convs if c["layer"] in names)
        roles = {}
        for suffix in ("conv1", "conv2"):
            layers = [
                l for l in producer["layers"] if l["layer"].endswith("." + suffix)
            ]
            roles[suffix] = dict(
                two_product_rows=sum(
                    l["work"]["actual_two_product_rows"] for l in layers
                ),
                total_rows=sum(l["work"]["merged_coordinate_vectors"] for l in layers),
                per_layer=[
                    dict(
                        layer=l["layer"],
                        two_product_fraction=l["work"]["actual_two_product_rows"]
                        / l["work"]["merged_coordinate_vectors"],
                    )
                    for l in layers
                ],
            )
        rows.append(
            dict(
                source=str(path.resolve().relative_to(repo)),
                rgb_size=ref["repeats"][0]["output_identity"]["shape"][2],
                selected_dense_3x3_macs=selected,
                all_dense_3x3_macs=sum(c["dense_macs"] for c in convs),
                selected_dense_3x3_mac_fraction=selected
                / sum(c["dense_macs"] for c in convs),
                raw_quality=raw["quality"],
                producer_quality=producer["quality"],
                raw_issued_vectors=raw["issued_vectors"],
                producer_issued_vectors=producer["issued_vectors"],
                issued_vector_ratio=producer["issued_vectors"] / raw["issued_vectors"],
                image_mse_ratio=producer["quality"]["image_mse"]
                / raw["quality"]["image_mse"],
                roles=roles,
            )
        )
    result = dict(
        runs=rows,
        limitations=[
            "Same reused condition at different resolutions; no pooling as independent samples. MAC shares are restricted to observed dense3x3 convolutions, not complete-request energy. Layer-role correlation does not establish a causal SiLU explanation."
        ],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
