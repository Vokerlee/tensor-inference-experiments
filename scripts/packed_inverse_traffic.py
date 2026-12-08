"""Audit matched decoder dispatches and expose conditional traffic crossovers.

No quantizer, packet compiler, decoder or product is imported. Cohort sweeps
reschedule independent recorded source rows; they are not measured chip cycles.
Interface bytes, operand bytes and prefix-state events are kept separate.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]
COHORTS = (16, 32, 64, 128, 256, 512)
GRID_KEYS = (
    "channel_start",
    "source_identity",
    "codes",
    "steps",
    "mode",
    "outlier",
    "mode_counts",
    "outlier_counts",
    "source_sse",
    "source_energy",
)


def grid_identity(group):
    raw = json.dumps(
        {k: group[k] for k in GRID_KEYS},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def expected_admission(active, mode, outlier, channels):
    if mode == 0 or channels not in (32, 64, 128):
        return False
    original = sum(active)
    if channels == 128:
        if mode == 1 or outlier == 1:
            count = (active[0] or active[2]) + (active[3] or active[2]) + int(active[1])
        elif outlier == 2:
            count = (active[0] or active[1]) + (active[3] or active[1]) + int(active[2])
        else:
            return False
    else:
        a = any(active[i] for i in (0, 1, 2) if mode != 2 or i != outlier)
        b = any(active[i] for i in (1, 2, 3) if mode != 2 or i != outlier)
        count = int(a) + int(b) + (int(active[outlier]) if mode == 2 else 0)
    return count < original


def global_rows(batch_start, regions, rows):
    rows = np.asarray(rows, np.int64)
    if (
        regions < 1
        or np.any(rows < 0)
        or np.any(rows >= 4 * regions)
        or len(rows) != len(set(rows.tolist()))
    ):
        raise ValueError(
            "unique tile-major rows within a complete region batch required"
        )
    return 4 * (batch_start + rows % regions) + rows // regions


def add_context(scenarios, identity, parts, rows, regions, start, outputs):
    ids = global_rows(start, regions, rows)
    width = sum(last - first for _, _, first, last in parts)
    for cohort, records in scenarios.items():
        groups, counts = np.unique(ids // cohort, return_counts=True)
        for group, count in zip(groups, counts):
            key = (*identity, int(group), parts)
            records[key] = records.get(key, 0) + int(count)
    return dict(
        issue_vectors=len(rows),
        valid_lhs_bytes=len(rows) * width,
        valid_mac_slots=len(rows) * width * outputs,
        materialized_pair_extra_bytes=2 * len(rows) * width if len(parts) > 1 else 0,
    )


def add(target, values):
    for key, value in values.items():
        target[key] = target.get(key, 0) + value


def audit(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete decoder campaign required")
    headers = path.parent / report["headers"]
    if digest(headers) != report["headers_sha256"]:
        raise ValueError("dispatch header container changed")
    cases = {c["case"]: c for c in report["cases"]}
    batch = report["settings"]["regions_per_batch"]
    if batch < 1:
        raise ValueError("positive region batch size required")
    expected_visits = set()
    for label, case in cases.items():
        for call in case["calls"]:
            h, w = call["input_shape"][-2:]
            count = len(range(0, h, 4)) * len(range(0, w, 4))
            expected_visits.update(
                (label, call["layer"], start) for start in range(0, count, batch)
            )
    reference_grids = {}
    traces = {}
    seen = set()
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            label, layer = record["case"], record["layer"]
            case = cases[label]
            call = next(c for c in case["calls"] if c["layer"] == layer)
            visit = (label, layer, record["batch_start"])
            if visit in seen:
                raise ValueError("duplicate decoder region batch")
            seen.add(visit)
            h, w = call["input_shape"][-2:]
            positions = [[y, x] for y in range(0, h, 4) for x in range(0, w, 4)]
            start = record["batch_start"]
            if (
                visit not in expected_visits
                or start % batch
                or record["locations_yx"] != positions[start : start + batch]
            ):
                raise ValueError("decoder region geometry differs")
            regions, total_outputs = (
                len(record["locations_yx"]),
                call["output_shape"][1],
            )
            expected_k = list(range(0, call["input_shape"][1], 256))
            if [g["channel_start"] for g in record["groups"]] != expected_k:
                raise ValueError("complete original K-group coverage required")
            for group in record["groups"]:
                first = group["channel_start"]
                key = (layer, start, first)
                if "matched_replay" not in case:
                    reference_grids.setdefault(label, {})[key] = grid_identity(group)
                    continue
                reference = case["matched_replay"]["reference"]
                if grid_identity(group) != reference_grids[reference][key]:
                    raise ValueError("same-grid current decisions or codes diverged")
                current = traces.setdefault(
                    label,
                    dict(
                        baseline={},
                        packed={},
                        contexts={
                            kind: {m: {} for m in COHORTS}
                            for kind in ("baseline", "packed")
                        },
                        stripes={},
                    ),
                )
                channels = group["source_identity"]["shape"][-1]
                flags = np.asarray(group["code_coordinate_active"], bool).reshape(
                    4, 4, 4 * regions
                )
                modes, outliers = (
                    np.asarray(group["mode"]),
                    np.asarray(group["outlier"]),
                )
                if [p["panel_start"] for p in group["packet_panels"]] != list(
                    range(0, total_outputs, 128)
                ):
                    raise ValueError("complete output panels required")
                for panel in group["packet_panels"]:
                    n = min(128, total_outputs - panel["panel_start"])
                    weight = np.asarray(
                        panel["weight_coordinate_active"], bool
                    ).reshape(4, 4)
                    stripe_key = (layer, first, panel["panel_start"])
                    stripe = current["stripes"].setdefault(
                        stripe_key,
                        dict(
                            channels=channels,
                            outputs=n,
                            windows=h * w // 4,
                            derived=set(),
                        ),
                    )
                    if [c["column"] for c in panel["columns"]] != list(range(4)):
                        raise ValueError("complete inverse columns required")
                    for column in panel["columns"]:
                        j = column["column"]
                        active = flags[:, j] & weight[:, j, None]
                        expected = [
                            expected_admission(
                                [bool(x) for x in active[:, row]],
                                int(modes[j, row]),
                                int(outliers[j, row]),
                                channels,
                            )
                            for row in range(4 * regions)
                        ]
                        if expected != column["admitted"]:
                            raise ValueError(
                                "independent zero-mask admission disagrees"
                            )
                        identity = (layer, first, panel["panel_start"], j)
                        for i in range(4):
                            rows = np.flatnonzero(active[i]).tolist()
                            parts = ((i, 1, 0, channels),)
                            add(
                                current["baseline"],
                                add_context(
                                    current["contexts"]["baseline"],
                                    identity,
                                    parts,
                                    rows,
                                    regions,
                                    start,
                                    n,
                                ),
                            )
                        context_seen = set()
                        for context in column["contexts"]:
                            parts = tuple(tuple(x) for x in context["parts"])
                            if (
                                parts in context_seen
                                or not parts
                                or sum(last - begin for _, _, begin, last in parts)
                                > 256
                                or any(
                                    i not in range(4)
                                    or sign not in (-1, 1)
                                    or not 0 <= begin < last <= channels
                                    for i, sign, begin, last in parts
                                )
                            ):
                                raise ValueError(
                                    "unique bounded signed weight context required"
                                )
                            context_seen.add(parts)
                            rows = context["rows"]
                            add(
                                current["packed"],
                                add_context(
                                    current["contexts"]["packed"],
                                    identity,
                                    parts,
                                    rows,
                                    regions,
                                    start,
                                    n,
                                ),
                            )
                            if len(parts) > 1:
                                stripe["derived"].add((j, parts))
    if seen != expected_visits:
        raise ValueError("complete decoder case/layer/region coverage required")
    results = {}
    for label, trace in traces.items():
        case = cases[label]
        reference = cases[case["matched_replay"]["reference"]]
        if (
            case["output_identity"] != reference["output_identity"]
            or case["vs_native"] != reference["vs_native"]
        ):
            raise ValueError("matched final words or quality differ")
        if [
            (c["layer"], c["input_identity"], c["output_identity"])
            for c in case["calls"]
        ] != [
            (c["layer"], c["input_identity"], c["output_identity"])
            for c in reference["calls"]
        ]:
            raise ValueError("matched layer trajectory differs")
        for kind, selected in (("baseline", reference), ("packed", case)):
            total = trace[kind]
            if total["issue_vectors"] != sum(
                c["work"]["issued_vectors"] for c in selected["calls"]
            ):
                raise ValueError("reconstructed issue count disagrees")
            total.update(
                fp32_interface_bytes=512 * total["issue_vectors"],
                padded_lhs_bytes=256 * total["issue_vectors"],
                padding_mac_slots=32768 * total["issue_vectors"]
                - total["valid_mac_slots"],
            )
        prefix_delta = 0
        for a, b in zip(case["calls"], reference["calls"]):
            aw, bw = a["work"], b["work"]
            if (
                aw["scalar_zero_synthesis"] != bw["scalar_zero_synthesis"]
                or aw["spatial_scalar_additions"] != bw["spatial_scalar_additions"]
                or aw["scalar_scale_multiplies"] != bw["scalar_scale_multiplies"]
            ):
                raise ValueError("common scale/spatial work contract differs")
            prefix_delta += (
                aw["scalar_assignments"]
                - bw["scalar_assignments"]
                + 2
                * (aw["vertical_scalar_additions"] - bw["vertical_scalar_additions"])
            )
        variants = {}
        for cohort in COHORTS:
            by_kind = {}
            for kind in ("baseline", "packed"):
                records = trace["contexts"][kind][cohort]
                weight_bytes = sum(
                    sum(last - begin for _, _, begin, last in key[-1])
                    * trace["stripes"][key[:3]]["outputs"]
                    for key in records
                )
                by_kind[kind] = dict(
                    weight_contexts=len(records),
                    valid_weight_program_bytes=weight_bytes,
                    padded_weight_program_bytes=len(records) * 32768,
                    minimum_context_rows=min(records.values(), default=0),
                    maximum_context_rows=max(records.values(), default=0),
                )
            actual_cohort = 4 * report["settings"]["regions_per_batch"]
            if cohort == actual_cohort and by_kind["packed"]["weight_contexts"] != sum(
                c["work"]["packet_weight_context_dispatches"] for c in case["calls"]
            ):
                raise ValueError("native context dispatch count disagrees")
            workspace = []
            for stripe in trace["stripes"].values():
                m, c, n = (
                    min(cohort, stripe["windows"]),
                    stripe["channels"],
                    stripe["outputs"],
                )
                derived = sum(
                    sum(last - begin for _, _, begin, last in parts) * n
                    for _, parts in stripe["derived"]
                )
                workspace.append(
                    dict(
                        source_code_bytes=16 * m * c,
                        baseline_weight_code_bytes=16 * c * n,
                        extra_cached_packet_code_bytes=derived,
                        reference_header_bytes=124 * m + 64 * n,
                        six_plane_bytes=24 * m * n,
                    )
                )
            variants[str(cohort)] = dict(
                **by_kind,
                valid_operand_interface_byte_delta=(
                    trace["packed"]["valid_lhs_bytes"]
                    - trace["baseline"]["valid_lhs_bytes"]
                    + by_kind["packed"]["valid_weight_program_bytes"]
                    - by_kind["baseline"]["valid_weight_program_bytes"]
                    + trace["packed"]["fp32_interface_bytes"]
                    - trace["baseline"]["fp32_interface_bytes"]
                ),
                workspace_upper_bounds=workspace,
            )
        results[label] = dict(
            reference=reference["case"],
            final_words_and_grids_exact=True,
            counters={k: trace[k] for k in ("baseline", "packed")},
            fp32_prefix_state_scalar_event_delta=prefix_delta,
            fp32_prefix_state_byte_delta=4 * prefix_delta,
            cohort_scenarios=variants,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    results = {p.parent.name: audit(p) for p in args.reports}
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            reports=results,
            limitations=[
                "Cohort sweeps reschedule independent rows of the recorded same-grid convolution; only the original cohort is a native execution measurement.",
                "Weight program bytes, LHS bytes, fixed return-interface bytes and prefix-state events are distinct counters, not a single measured memory transaction or energy.",
                "Prefix state may live in registers or SRAM. Return-interface energy coefficients must not also include state writes if those writes are priced separately.",
                "Valid MAC slots can still contain zero-valued operands; padding-slot and valid-slot energies are unknown. No nonzero-MAC count or energy gain is established.",
                "Direct bank gathering is a proposed interface. Materialized multi-segment inputs incur additional read/write bytes, and row compaction/metadata remain paid.",
                "Workspace includes resident original-plus-derived weight caches as a conservative layout, not a minimal requirement; streamed contexts alter both capacity and traffic.",
                "Current source range gathering/encoding and full-model task quality remain additional considerations.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
