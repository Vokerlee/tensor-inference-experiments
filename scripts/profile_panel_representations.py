"""Compare paid N reuse across raw, producer and materialized F2 controls."""

import argparse
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from joint_raw_winograd import axis_inventory
from panel_reuse_counts import EXTRA_ACTIONS, raw_point, result_bytes
from panel_reuse_producer import producer_point
from producer_stream_retention import ProducerPolicy
from raw_winograd_retention import Shape
from winograd_representation_actions import ACTION_NAMES


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "profile_panel_representations.py",
    "panel_reuse_counts.py",
    "panel_reuse_producer.py",
    "producer_stream_retention.py",
    "joint_raw_winograd.py",
    "raw_winograd_retention.py",
    "winograd_representation_actions.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)
SHAPES = (
    Shape(128, 128, 1024, 512),
    Shape(256, 256, 512, 512),
    Shape(512, 512, 512, 256),
    Shape(512, 512, 256, 256),
)


def action_vector(row):
    return row["actions"] | row["extra_actions"]


def pareto(rows):
    vectors = [action_vector(row) for row in rows]
    varying = [
        key
        for key in (*ACTION_NAMES, *EXTRA_ACTIONS)
        if len({vector[key] for vector in vectors}) > 1
    ]
    ordered = sorted(
        rows,
        key=lambda row: (
            *(action_vector(row)[key] for key in varying),
            row["argument_reserved_bytes"],
            row["result_reserved_bytes"],
            *row["tile_windows"],
        ),
    )
    kept, kept_vectors = [], []
    for row in ordered:
        vector = tuple(action_vector(row)[key] for key in varying)
        if not any(
            all(a <= b for a, b in zip(old, vector, strict=True))
            for old in kept_vectors
        ):
            kept.append(row)
            kept_vectors.append(vector)
    return kept


def enumerate_profile(shape, block, build, *, paired):
    rows = []
    for y in axis_inventory(shape.height):
        if result_bytes(y[0], block, paired=paired) > 2 * 1024**2:
            break
        for x in axis_inventory(shape.width):
            if result_bytes(y[0] * x[0], block, paired=paired) > 2 * 1024**2:
                break
            row = build(y, x)
            if row is not None:
                rows.append(row)
    return dict(
        shape=asdict(shape),
        panel_block=block,
        candidate_count=len(rows),
        frontier=pareto(rows),
    )


def inherited_materialized(parent, shape):
    for index, profile in enumerate(parent["profiles"]):
        policy = profile["policy"]
        if (
            profile["shape"] != asdict(shape)
            or profile["representation"] == "producer-local-recode"
            or profile["line_bytes"] != 0
            or policy["weights"] != "padded"
            or policy["cache"] != "mru"
        ):
            continue
        rows = []
        for row_index, original in enumerate(profile["frontier"]):
            row = {
                key: value for key, value in original.items() if key != "weight_replay"
            }
            # One explicit preparation-column copy, then ordinary array reads
            # for every N panel. Keep that legacy copy rather than assuming a
            # direct-fill hardware graph or removing unproved buffer accesses.
            values = (
                16
                * ((shape.height + 1) // 2)
                * ((shape.width + 1) // 2)
                * shape.channels
            )
            extra = dict.fromkeys(EXTRA_ACTIONS, 0)
            extra["operand_code_buffer_read_bytes"] = values * (
                1 + shape.outputs // 128
            )
            row.update(extra_actions=extra, parent_row=row_index)
            rows.append(row)
        yield dict(
            representation="materialized",
            shape=asdict(shape),
            panel_block=1,
            policy=policy,
            parent_profile=index,
            stage_budget=profile["available_general_stage_budget"],
            frontier=rows,
            candidate_count=profile["candidate_count"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(gzip.decompress(args.parent.read_bytes()))
    if parent["status"] != "complete":
        raise ValueError("a complete historical representation capsule is required")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent=dict(
            path=str(args.parent.resolve().relative_to(ROOT)),
            sha256=digest(args.parent),
        ),
        action_names=list(ACTION_NAMES),
        extra_action_names=list(EXTRA_ACTIONS),
        profiles=[],
        scope=[
            "Known blocking/cache controls and logical action inventories, not a new quantization algorithm, physical schedule, chip timing or energy measurement.",
            "Two2MiB arenas, aligned K256/N128, padded weight contexts, cold-start MRU, im2col outside arguments. Raw and producer retain separate numerical contracts; equal quality is not presumed.",
            "Each active N panel pays a complete six-plane/control arena. A one-row stream cannot share preparations across panels. Producer caches retain both digit slots, staging and returned metadata; only present digit payloads are copied/read.",
            "One/two-part producer envelopes do not extrapolate frozen-sample digit fractions to full images. BF16 general-memory source and other graph consumers remain unchanged.",
            "Materialized controls are reused from the hash-bound audited parent: they already prepare once for all N panels, retain their explicit copy, stage allowance and single-panel receiver. Added code-buffer reads are logical values, not bank transactions.",
            "No model, new product, capture, checkpoint or output tensor is generated. Input producer readiness, physical ports/queues, SRAM transactions, circuit widths and full-system energy remain outside this capacity/action screen.",
        ],
    )
    for shape in SHAPES:
        blocks = [block for block in (1, 2, 4) if (shape.outputs // 128) % block == 0]
        for source, loop in product(("retained", "stripe"), ("cohort", "panel")):
            for layout in ("stream", "column", "coordinate"):
                for block in [1] if layout == "stream" else blocks:
                    profile = enumerate_profile(
                        shape,
                        block,
                        lambda y, x: raw_point(
                            shape, source, loop, layout, block, y, x
                        ),
                        paired=False,
                    )
                    profile.update(
                        representation="raw",
                        layout=layout,
                        policy=dict(source=source, loop=loop),
                    )
                    report["profiles"].append(profile)
            headers = (
                ("source", "current")
                if source == "retained" and shape.channels > 256
                else ("source",)
            )
            for header, parts, layout in product(
                headers, (1, 2), ("stream", "coordinate")
            ):
                policy = ProducerPolicy(source, loop, headers=header)
                for block in [1] if layout == "stream" else blocks:
                    for fill in ["copy"] if layout == "stream" else ["copy", "direct"]:
                        profile = enumerate_profile(
                            shape,
                            block,
                            lambda y, x: producer_point(
                                shape,
                                policy,
                                layout,
                                block,
                                y,
                                x,
                                parts=parts,
                                fill=fill,
                            ),
                            paired=True,
                        )
                        profile.update(
                            representation="producer",
                            layout=layout,
                            fill=fill,
                            policy=asdict(policy),
                            parts=parts,
                        )
                        report["profiles"].append(profile)
        report["profiles"].extend(inherited_materialized(parent, shape))
        save_report(args.output / "report.json", report)
        print("SHAPE_COMPLETE", asdict(shape), flush=True)
    report.update(
        status="complete",
        profile_count=len(report["profiles"]),
        frontier_rows=sum(len(item["frontier"]) for item in report["profiles"]),
    )
    save_report(args.output / "report.json", report)
    print(
        dict(
            status="complete",
            profiles=report["profile_count"],
            rows=report["frontier_rows"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
