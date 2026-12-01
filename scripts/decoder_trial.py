"""Durable per-input evidence for numerical decoder comparison campaigns."""

from pathlib import Path
import os

import numpy as np

from activation_pilot import write_json
from sana_decoder_feedback import image_values, metrics, save_outputs


def run(output: Path, report: dict, inputs: np.ndarray, reference: np.ndarray,
        decode, contexts: dict):
    """Keep completed input outputs even if a later input or case raises.

    Each factory receives the mutable case record and returns a context manager.
    The decoder callback accepts one batched NumPy input and returns RGB NCHW FP32.
    """
    if (len(inputs) != len(reference) or not len(inputs) or reference.ndim != 4
            or reference.shape[1] != 3 or next(iter(contexts), None) != "original"):
        raise ValueError("matching nonempty inputs, RGB references and original-first campaign required")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "report.json"
    report.update(status="running", cases=[])
    write_json(path, report)
    for label, factory in contexts.items():
        case = {"case": label, "status": "running", "calls": [], "per_input": []}
        report["cases"].append(case)
        write_json(path, report)
        outputs = []
        with factory(case):
            for index, value in enumerate(inputs):
                first = len(case["calls"])
                raw = decode(value[None])
                expected = reference[index:index + 1]
                if raw.shape != expected.shape or not np.isfinite(raw).all():
                    raise ValueError("decoder output must be finite and match its reference shape")
                if label == "original" and not np.array_equal(raw, expected):
                    raise ValueError("unchanged decoder differs from captured reference")
                for call in case["calls"][first:]:
                    call["input_index"] = index
                case["per_input"].append({
                    "index": index, "raw_vs_original": metrics(raw, expected),
                    "image_vs_original": metrics(image_values(raw), image_values(expected)),
                    **save_outputs(output / label / f"input-{index:04d}", raw),
                })
                outputs.append(raw)
                write_json(path, report)
                os.sync()
                print(f"{label}: preserved {index + 1}/{len(inputs)}", flush=True)
        joined = np.concatenate(outputs)
        case.update(status="complete", raw_vs_original=metrics(joined, reference),
                    image_vs_original=metrics(image_values(joined), image_values(reference)),
                    **save_outputs(output / label, joined))
        write_json(path, report)
        os.sync()
        print(label, case["image_vs_original"], flush=True)
    report["status"] = "complete"
    write_json(path, report)
    os.sync()
    return report
