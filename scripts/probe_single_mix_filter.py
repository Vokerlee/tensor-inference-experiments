"""Reproduce narrow-filter source menus on hash-bound spatial/video captures."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from single_mix_filter import filter_menu
from temporal_source_screen import encode_source

ROOT = Path(__file__).resolve().parents[1]


def imported_sources():
    scripts = ROOT / "scripts"
    return sorted({
        Path(module.__file__).name
        for module in list(sys.modules.values())
        if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().parent == scripts.resolve()
        and Path(module.__file__).suffix == ".py"
    })


def source_rows(values, layout):
    """Keep actual native pair boundaries; never connect separate calls."""
    if layout == "spatial6":
        if values.ndim != 4 or values.shape[-2:] != (6, 6):
            raise ValueError("spatial6 requires [regions,C,6,6]")
        return np.concatenate([
            values[:, :, y:y + 4, x:x + 3]
            .transpose(2, 0, 3, 1).reshape(4, len(values), -1)
            for y in (0, 2) for x in range(4)
        ], axis=1)
    if layout == "temporal-channel-major":
        if values.ndim != 4 or values.shape[1] != 4 or values.shape[-1] % 9:
            raise ValueError("temporal source requires [pairs,4,M,C*9]")
        pairs, _, rows, width = values.shape
        if pairs == 0:
            return None
        return (
            values.reshape(pairs, 4, rows, width // 9, 9)
            .transpose(1, 0, 2, 4, 3).reshape(4, pairs * rows, width)
        )
    raise ValueError("unknown source layout")


def load_source(root, record, limit):
    path = (root / record["arrays"]).resolve()
    path.relative_to(root.resolve())
    if path.stat().st_size > limit or digest(path) != record["arrays_sha256"]:
        raise ValueError("capture budget or SHA256 check failed")
    with np.load(path, allow_pickle=False) as archive:
        # Bound decoded allocation as well as compressed file size.
        import zipfile

        with zipfile.ZipFile(path) as container:
            if container.getinfo(record["array_key"] + ".npy").file_size > limit:
                raise ValueError("decoded source exceeds the declared budget")
        values = archive[record["array_key"]]
    return source_rows(values, record["layout"])


def summarize(costs):
    return {
        key: int(value.sum())
        for key, value in costs.items()
        if key != "single_mix_eligibility"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--block", type=int, choices=(128, 256), default=256)
    parser.add_argument("--source-mib", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source_mib < 1:
        parser.error("positive per-source budget required")
    provenance = source_provenance(ROOT, imported_sources())
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != 1 or not manifest.get("sources"):
        raise ValueError("a nonempty version1 source manifest is required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running", **provenance, manifest_sha256=digest(args.manifest),
        activation_bits=8, source_block=args.block, weight_code_bound=63,
        weights_measured=False, operators=[],
        limits=[
            "Source-only same-grid W7 menu; prepared weight combinations fit by the W7 bound.",
            "Four-product weight legality is optimistic; explicit five-only counts bound this comparison.",
            "INT8 K256/N128 is proposed hardware; source/statistics counts are not measured energy.",
            "No new model, weight loading, capture or changed-state quality evaluation.",
            "All pairs stay inside their recorded native call; no future-call lookahead.",
            "Setup, bank programming, compaction, metadata and observer costs remain unpaid.",
        ],
    )
    for index, record in enumerate(manifest["sources"]):
        rows = load_source(args.input_root, record, args.source_mib * 1024**2)
        current = dict(source=record, index=index)
        if rows is None:
            current["status"] = "no-native-output-pair"
            report["operators"].append(current)
            continue
        codes, exponents = encode_source(torch.from_numpy(rows), 8, args.block)
        grouped = codes.numpy().reshape(4, codes.shape[1], -1, args.block)
        steps = exponents.numpy()
        costs = filter_menu(grouped, steps)
        counts = summarize(costs)
        filename = f"operator{index:03d}-plan.npz"
        arrays = {
            key: value.astype(np.int8)
            for key, value in costs.items() if key != "single_mix_eligibility"
        }
        arrays.update(
            exponents=steps.astype(np.int16),
            **{
                "legal_" + sign: value
                for sign, value in costs["single_mix_eligibility"].items()
            },
        )
        np.savez_compressed(args.output / filename, **arrays)
        panels = (record["output_channels"] + 127) // 128
        if panels < 1:
            raise ValueError("positive output-channel count required")
        current.update(
            status="complete", source_shape=list(rows.shape),
            row_groups=int(np.prod(grouped.shape[1:3])), n128_panels=panels,
            codes=array_identity(codes.numpy()), counts=counts,
            n128_weighted={key: value * panels for key, value in counts.items()},
            arrays=filename, arrays_sha256=digest(args.output / filename),
        )
        report["operators"].append(current)
        save_report(args.output / "report.json", report)
    complete = [row for row in report["operators"] if row["status"] == "complete"]
    keys = list(complete[0]["counts"]) if complete else []
    report.update(
        status="complete",
        totals={key: sum(row["counts"][key] for row in complete) for key in keys},
        n128_weighted={key: sum(row["n128_weighted"][key] for row in complete) for key in keys},
    )
    save_report(args.output / "report.json", report)
    print(json.dumps(dict(status="complete", operators=len(complete), totals=report["n128_weighted"])))


if __name__ == "__main__":
    main()
