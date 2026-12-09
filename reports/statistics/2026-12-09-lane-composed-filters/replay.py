"""Screen saved current sources for common-decoder K-lane composition.

Cohorts follow stored sampled-row ordering, NOT a reconstructed physical tile
trace. This checks an admission hypothesis and charges explicit rebuilt weight
payload; no models, receiving GEMMs or additional captures are used.
"""

import argparse
import gzip
from io import BytesIO
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_evidence import source_provenance
from filter_catalogue import canonical
from probe_single_mix_filter import imported_sources, load_source
from temporal_source_screen import encode_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sana", "wan"), required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--baseline-capsule", type=Path, default=HERE.parent / "2026-12-09-bounded-filter-catalogue")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, imported_sources())
    args.output.mkdir(parents=True, exist_ok=False)
    data = args.dataset
    capsule = args.baseline_capsule
    baseline_report = json.loads(gzip.decompress((capsule / f"results/{data}-public.json.gz").read_bytes()))
    baseline_rows = baseline_report["operators"]
    algorithms = json.loads((capsule / "catalogue.json").read_text())["algorithms"]
    manifest_path = capsule / f"input-manifests/{data}.json"
    manifest = json.loads(manifest_path.read_text())
    groups = defaultdict(list)
    for i, algorithm in enumerate(algorithms):
        groups[tuple(sorted(tuple(term["output"]) for term in algorithm["terms"]))].append(i)
    groups = list(sorted(groups.items()))
    forms = sorted({canonical(term["source"]) for algorithm in algorithms for term in algorithm["terms"]})
    form_index = {form: i for i, form in enumerate(forms)}
    torch.set_num_threads(2)
    report = dict(status="running", runtime_provenance=provenance, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                  catalogue_sha256=sha256((capsule / "catalogue.json").read_bytes()).hexdigest(),
                  source_contract="A8/POT/G256; all formed lanes aligned to each row's common fine exponent",
                  groups=[dict(output_decoder=decoder, algorithms=indices) for decoder, indices in groups], operators=[])
    for index, record in enumerate(manifest["sources"]):
        values = load_source(args.input_root, record, 64 * 1024**2)
        codes, exponents = encode_source(torch.from_numpy(values), 8, 256)
        codes = codes.numpy().reshape(4, codes.shape[1], -1, 256).astype(np.int16)
        exponents = exponents.numpy()
        active = np.any(codes, axis=-1)
        minimum = np.min(np.where(active, exponents, 1000), axis=0)
        minimum = np.where(active.any(axis=0), minimum, 0)
        maximum = np.max(np.where(active, exponents, -1000), axis=0)
        domain = maximum - minimum <= 1
        shifts = np.where(active, exponents - minimum, 0)
        fine = np.left_shift(codes, np.clip(shifts, 0, 1)[..., None])
        form_legal = np.stack([np.abs(sum(form[i] * fine[i] for i in range(4))) <= 127 for form in forms])
        legality = []
        for algorithm in algorithms:
            required = [form_index[canonical(term["source"])] for term in algorithm["terms"]]
            legality.append(np.all(form_legal[required], axis=0))
        lane_legal = np.stack(legality)
        # All aligned transformed lanes fit127. Each output has <=4 terms,
        # kernel L1<=2: 8*127*63*256<2^24 bounds every binary32 prefix.
        lane_legal &= domain[None, ..., None]
        receipt = baseline_rows[index]
        if receipt["source"] != record:
            raise ValueError("baseline source identity differs from the manifest")
        with zipfile.ZipFile(capsule / "row-plans.zip") as container:
            payload = container.read(f"{data}/public/{receipt['arrays']}")
        if sha256(payload).hexdigest() != receipt["arrays_sha256"]:
            raise ValueError("baseline array hash mismatch")
        with np.load(BytesIO(payload), allow_pickle=False) as previous:
            baseline = previous["selected_with_four"]
        rows, chunks = baseline.shape
        panels = (record["output_channels"] + 127) // 128
        arrays, observations = {}, []
        for width in (1, 4, 16, 64):
            counts = dict(cohorts=0, eligible=0, adopted=0, baseline_products=0,
                          selected_products=0, rebuilt_weight_code_bytes=0,
                          lane_mode_bytes=0, fixed_global_unavailable_adoptions=0)
            plans, adopted_coordinates, adopted_modes = [], [], []
            for start in range(0, rows, width):
                stop = min(start + width, rows)
                height = stop - start
                same_mode_m = np.all(lane_legal[:, start:stop], axis=1)
                eligible_groups = np.stack([np.any(same_mode_m[indices], axis=0).all(axis=-1)
                                            for _, indices in groups])
                eligible = eligible_groups.any(axis=0)
                before = baseline[start:stop].sum(axis=0).astype(np.int32)
                adopted = eligible & (5 * height < before)
                selected = np.where(adopted, 5 * height, before)
                group_choice = np.where(adopted, eligible_groups.argmax(axis=0), -1).astype(np.int8)
                static_legal = same_mode_m.all(axis=-1).any(axis=0)
                for chunk in np.flatnonzero(adopted):
                    group_index = int(group_choice[chunk])
                    indices = groups[group_index][1]
                    candidates = same_mode_m[indices, chunk]
                    if not candidates.any(axis=0).all():
                        raise ValueError("chosen decoder has no legal lane mode")
                    modes = np.asarray(indices, dtype=np.int8)[candidates.argmax(axis=0)]
                    adopted_coordinates.append((start, stop, int(chunk), group_index))
                    adopted_modes.append(modes)
                counts["cohorts"] += chunks
                counts["eligible"] += int(eligible.sum())
                counts["adopted"] += int(adopted.sum())
                counts["baseline_products"] += int(before.sum()) * panels
                counts["selected_products"] += int(selected.sum()) * panels
                counts["rebuilt_weight_code_bytes"] += int(adopted.sum()) * 5 * 256 * 128 * panels
                counts["lane_mode_bytes"] += int(adopted.sum()) * 256
                counts["fixed_global_unavailable_adoptions"] += int((adopted & ~static_legal).sum())
                plans.append(np.stack((before, selected, group_choice.astype(np.int32), static_legal.astype(np.int32))))
            arrays[f"cohort{width}"] = np.stack(plans)
            arrays[f"cohort{width}_adoptions"] = np.asarray(adopted_coordinates, dtype=np.int32).reshape(-1, 4)
            arrays[f"cohort{width}_lane_modes"] = (
                np.stack(adopted_modes) if adopted_modes else np.empty((0, 256), dtype=np.int8)
            )
            observations.append(dict(width=width, **counts))
        np.savez_compressed(args.output / f"operator{index:03d}.npz", **arrays)
        report["operators"].append(dict(index=index, source=record, source_shape=list(values.shape),
                                         rows=rows, chunks=chunks, panels=panels, observations=observations))
        print(json.dumps(dict(index=index, observations=observations)), flush=True)
    totals = []
    for i, width in enumerate((1, 4, 16, 64)):
        keys = [key for key in report["operators"][0]["observations"][i] if key != "width"]
        current = {key: sum(row["observations"][i][key] for row in report["operators"]) for key in keys}
        current["saved_products"] = current["baseline_products"] - current["selected_products"]
        current["saved_issue_and_return_bytes"] = current["saved_products"] * (256 + 512)
        totals.append(dict(width=width, **current))
    report.update(status="complete", totals=totals, limits=[
        "Stored sampled-row cohorts are not physical contiguous tiles or full-network trajectories.",
        "Baseline already includes zero/sign reuse, all46 fixed schemes and optimistic four-product legality.",
        "Five rebuilt matrices per adopted K/N panel are explicitly charged; a virtual bank-row mux is another implementation.",
        "Whole-cohort weighted cost compared; no per-row-changing weight matrix is assumed.",
        "Source observer/transforms, bank reads, metadata traffic, reconstruction and physical timing/energy remain extra."])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="complete", dataset=data, totals=totals)))


if __name__ == "__main__":
    main()
