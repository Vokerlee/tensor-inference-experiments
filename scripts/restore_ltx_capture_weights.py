#!/usr/bin/env python3
"""Rehydrate captured weight attachments from pinned local checkpoint tensors.

Compact source/native-region arrays and the original parent report are required.
No network download or model execution; each reconstructed NPZ must match its
original whole-file SHA256 before the parent report is installed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from array_evidence_audit import digest
from ltx_capture_data import attachment


ROOT = Path(__file__).resolve().parents[1]


def leaf(directory, filename):
    if filename in ("", ".", "..") or Path(filename).name != filename:
        raise ValueError("owned capture attachments must be local basenames")
    return directory / filename


def restore(compact, parent_report, checkpoint, output):
    compact, parent_report, checkpoint, output = map(
        Path, (compact, parent_report, checkpoint, output)
    )
    child = json.loads((compact / "report.json").read_text())
    parent = json.loads(parent_report.read_text())
    parent_sha = digest(parent_report)
    if (
        child["status"] != "complete"
        or parent["status"] != "complete"
        or child.get("parent_capture_sha256") != parent_sha
        or len(child["calls"]) != len(parent["calls"])
        or child["checkpoint"] != parent["checkpoint"]
    ):
        raise ValueError(
            "compact capture must declare this complete matching owned-weight parent"
        )
    checkpoint_sha = digest(checkpoint)
    if checkpoint_sha != parent["checkpoint"]["weight_sha256"]:
        raise ValueError("local checkpoint differs from pinned weight identity")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean reconstruction sources required")
    import torch
    from safetensors import safe_open

    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        scope=__doc__,
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={
            name: digest(ROOT / "scripts" / name)
            for name in (
                "restore_ltx_capture_weights.py",
                "ltx_capture_data.py",
                "array_evidence_audit.py",
            )
        },
        compact_report_sha256=digest(compact / "report.json"),
        parent_report_sha256=parent_sha,
        checkpoint_sha256=checkpoint_sha,
        calls=[],
    )
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        for index, (before, after) in enumerate(zip(parent["calls"], child["calls"])):
            if before["layer"] != after["layer"]:
                raise ValueError("compact/owned layer order differs")
            arrays = attachment(compact, after["arrays"], after["arrays_sha256"])
            key = "decoder." + before["layer"] + ".weight"
            weight = weights.get_tensor(key).to(torch.bfloat16).float().numpy()
            if hashlib.sha256(weight.tobytes()).hexdigest() != before["weight_sha256"]:
                raise ValueError(
                    "decoded checkpoint tensor differs from captured module"
                )
            target = leaf(output, before["arrays"])
            # Original owned capture order is part of whole-container identity.
            np.savez_compressed(
                target,
                patches=arrays["patches"],
                native_regions=arrays["native_regions"],
                positions=arrays["positions"],
                weight=weight,
                bias=arrays["bias"],
            )
            if digest(target) != before["arrays_sha256"]:
                raise ValueError(
                    "reconstructed NPZ differs; source regions or serialization environment changed"
                )
            result["calls"].append(
                dict(
                    index=index,
                    arrays=before["arrays"],
                    arrays_sha256=before["arrays_sha256"],
                    checkpoint_tensor=key,
                )
            )
            (output / "weight-restoration.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(index, "PASS", before["arrays"], flush=True)
    baseline = parent["baseline"]
    source = leaf(compact, child["baseline"]["arrays"])
    if digest(source) != baseline.get("arrays_sha256", baseline.get("sha256")):
        raise ValueError("compact native baseline differs from owned parent")
    shutil.copyfile(source, leaf(output, baseline["arrays"]))
    installed = compact / "installed_autoencoder_kl_ltx.py"
    if digest(installed) != parent["installed_source_sha256"]:
        raise ValueError("installed model source differs from owned parent")
    shutil.copyfile(installed, output / installed.name)
    shutil.copyfile(parent_report, output / "report.json")
    assert digest(output / "report.json") == parent_sha
    result["status"] = "complete"
    (output / "weight-restoration.json").write_text(json.dumps(result, indent=2) + "\n")
    print("COMPLETE", len(result["calls"]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--parent-report", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="local pinned safetensors file"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    restore(args.compact, args.parent_report, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
