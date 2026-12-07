"""Check complete trajectory identities and explicitly separate service resources.

No numerical receiver is imported. This checks recorded identities and work
invariants; the frozen receiver's independent histogram audit, not this JSON
reader, validates source routing decisions. Counts are not cycles or energy.
"""

import argparse
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import source_provenance, complete_report, save_report


def totals(calls, domain):
    result = {}
    for call in calls:
        for key, value in call["receiver_work"][domain].items():
            if type(value) is int:
                result[key] = result.get(key, 0) + value
    return result


def audit(current, historical):
    assert current["status"] == historical["status"] == "complete"
    assert (
        current["native_matches_historical_bytes"]
        and current["native_repeat_matches_bytes"]
    )
    assert current["settings"] == historical["settings"]
    for key in (
        "native_final_identity",
        "native_prediction_identities",
        "native_step_identities",
    ):
        assert current[key] == historical[key]
    checked = []
    for variant in current["variants"]:
        previous = next(
            v for v in historical["variants"] if v["mode"] == variant["mode"]
        )
        for key in (
            "final_identity",
            "final_vs_native",
            "predictions_vs_native",
            "steps_vs_native",
        ):
            assert variant[key] == previous[key], (variant["mode"], key)
        assert len(variant["calls"]) == len(previous["calls"]) == 56
        for call, old in zip(variant["calls"], previous["calls"], strict=True):
            for key in (
                "block",
                "source",
                "output",
                "source_grid_sha256",
                "weight_grid_sha256",
                "offset_metadata_sha256",
            ):
                assert call[key] == old[key], key
            m, k = call["input_shape"]
            n = call["output_shape"][1]
            rows, panels = m * ((k + 255) // 256), (n + 127) // 128
            sources, products = (
                call["receiver_work"][domain] for domain in ("sources", "products")
            )
            assert sources["source_values"] == m * k
            assert sources["rows"] == rows
            assert products["logical_low_array_vectors"] == rows * panels
            assert products["additional_policy_matrix_products"] == 0
            assert products["floating_offset_vector_uses"] == (
                rows * panels if call["mean"] != "none" else 0
            )
            assert (
                sources["additional_source_counter_bits"]
                == rows
                * (current["sparse_limit"] + 1).bit_length()
                * dict(binary=0, middle=1, header=2)[current["byte_window_family"]]
            )
        checked.append(
            dict(
                mode=variant["mode"],
                calls=56,
                full_historical_identities_exact=True,
                final_identity=variant["final_identity"],
                final_vs_native=variant["final_vs_native"],
                sources=totals(variant["calls"], "sources"),
                products=totals(variant["calls"], "products"),
            )
        )
    assert {v["mode"] for v in checked} == set(current["modes"])
    return checked


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        root, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    old = complete_report(args.historical.parent)
    header = complete_report(args.header.parent)
    binary = complete_report(args.binary.parent)
    assert header["byte_window_family"] == "header" and header["sparse_limit"] == 8
    assert binary["byte_window_family"] == "binary" and binary["sparse_limit"] == 16
    first, second = audit(header, old), audit(binary, old)
    new = next(v for v in first if v["mode"] == "a9")
    base = next(v for v in second if v["mode"] == "a9")
    # This pair is a matched stronger baseline, not a proof of the globally
    # best threshold under every physical cost or each source context.
    differences = {
        key: new["products"][key] - base["products"][key]
        for key in (
            "logical_low_array_vectors",
            "logical_high_array_vectors",
            "sparse_weight_row_reads",
            "integer_center_vector_uses",
        )
    }
    args.output.resolve().relative_to(root / "results")
    args.output.parent.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output,
        dict(
            status="complete",
            **provenance,
            scope=__doc__,
            parent_sha256={
                name: digest(getattr(args, name))
                for name in ("header", "binary", "historical")
            },
            header=first,
            binary=second,
            ordinary_header_minus_binary=differences,
            limitations=[
                "Recorded output identities and structural action invariants, not independent full-row numerical reconstruction or physical port validation.",
                "The independent frozen histogram audit covers68 captured calls; these complete trajectories cover one existing SANA prompt only.",
                "No new VAE decoding; unchanged final latents preserve the prior decoder inputs.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
