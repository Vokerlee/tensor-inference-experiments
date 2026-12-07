"""Two-resource conditional cost screen, explicitly not a chip energy model.

Omit scalar/vector, setup, metadata and buffering costs on both sides. Compute
the core/read cost ratio needed within this declared model to beat every
fixed baseline under optimistic Q8 and unpacked Q16 row-payload alternatives.
"""

import argparse
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


def interval(candidate, others):
    lower = 0.0
    upper = None
    for other in others:
        da = other["array_vectors"] - candidate["array_vectors"]
        dw = candidate["weight_row_equivalents"] - other["weight_row_equivalents"]
        if da > 0:
            lower = max(lower, dw / da)
        elif da < 0:
            bound = dw / da
            upper = bound if upper is None else min(upper, bound)
        elif dw > 0:
            return None
    if upper is not None and lower >= upper:
        return None
    return dict(lower_exclusive=lower, upper_exclusive=upper)


def summarize(screen):
    data = json.loads(screen.read_text())
    assert data["status"] == "complete" and len(data["operators"]) == 48
    totals = {}
    pair_words = 0
    for op in data["operators"]:
        pair_words += op["pair_check"]["integer_values_checked_per_variant"]
        for g in op["source_groups"]:
            panels = g["output_panels"]
            for c in g["frontier"]["baseline"]:
                key = f"baseline/ctz{int(c['normalize'])}/limit{c['limit']}"
                w = c["work"]
                row = totals.setdefault(
                    key,
                    dict(
                        kind="baseline",
                        array_vectors=0,
                        transformed_weight_rows=0,
                        spatial_weight_rows=0,
                    ),
                )
                row["array_vectors"] += panels * (
                    w["low_array_vectors"] + w["high_array_vectors"]
                )
                row["transformed_weight_rows"] += panels * w["sparse_weight_row_uses"]
            for c in g["frontier"]["hybrid"]:
                key = f"low{c['bits']}/ctz{int(c['normalize'])}/limit{c['limit']}"
                w = c["main"]
                s = c["spatial"]
                row = totals.setdefault(
                    key,
                    dict(
                        kind="hybrid",
                        array_vectors=0,
                        transformed_weight_rows=0,
                        spatial_weight_rows=0,
                        spatial_coefficient_multiplies=0,
                        residual_vector_adds=0,
                    ),
                )
                row["array_vectors"] += panels * (
                    w["low_array_vectors"] + w["high_array_vectors"]
                )
                row["transformed_weight_rows"] += panels * w["sparse_weight_row_uses"]
                row["spatial_weight_rows"] += panels * s["sparse_weight_row_uses"]
                row["spatial_coefficient_multiplies"] += (
                    panels * s["sparse_coefficient_vector_multiplies"]
                )
                row["residual_vector_adds"] += (
                    panels * s["residual_accumulation_vector_adds"]
                )
    scenarios = {}
    for bytes_per_row in (128, 256):
        points = [
            dict(
                policy=k,
                **v,
                weight_row_equivalents=v["transformed_weight_rows"]
                + bytes_per_row / 128 * v["spatial_weight_rows"],
            )
            for k, v in totals.items()
        ]
        baseline = [p for p in points if p["kind"] == "baseline"]
        bounds = []
        for point in points:
            if point["kind"] == "hybrid":
                bounds.append(
                    dict(
                        **point,
                        beats_all_baselines=interval(point, baseline),
                        global_lower_envelope_interval=interval(point, points),
                    )
                )
        scenarios[str(bytes_per_row)] = dict(
            spatial_row_bytes=bytes_per_row,
            read_equivalent_bytes=128,
            baseline=baseline,
            hybrid=bounds,
        )
    return dict(
        status="complete",
        screen_sha256=digest(screen),
        operators=48,
        source_groups=sum(len(o["source_groups"]) for o in data["operators"]),
        paired_integer_words_per_variant=pair_words,
        exact_pair_variants=3,
        scenarios=scenarios,
        cost_definition="C = R * array_vectors + transformed_W8_row_uses + (spatial_row_bytes/128) * spatial_row_uses; R is an assumed array-vector cost in128B row-read-equivalent units, NOT a measured energy ratio.",
        limitations=[
            "Only two resources; vector arithmetic, integer width, storage, routing, classifier, CTZ, setup and port contention are excluded on both sides. These are conditional model thresholds, not necessary physical-energy bounds.",
            "128B spatial rows optimistically assume Q8 although recovered filters can require more bits.256B is an unpacked I16 alternative, not a physical-bank measurement.",
            "Thresholds cannot establish a speedup, energy gain or physical impossibility. They identify what hardware characterization would need to justify.",
            "Exact integer contribution checks do not establish complete-network quality.",
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(
        Path(__file__).resolve().parents[1],
        (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py"),
    )
    r = summarize(a.screen)
    r.update(provenance)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(a.output, r)
    print(
        "CROSS_DOMAIN_COST", r["source_groups"], r["paired_integer_words_per_variant"]
    )


if __name__ == "__main__":
    main()
