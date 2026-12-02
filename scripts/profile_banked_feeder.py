#!/usr/bin/env python3
"""Apply a conditional bank-read model to existing decoder geometry reports."""

import argparse
import gzip
import hashlib
import json
from math import ceil, prod
from pathlib import Path
import platform

from banked_feeder import FeederGeometry, read_phase_counts

LAYOUTS = ("linear", "fixed-skew", "kernel-skew")
LIMITATIONS = [
    "Known bank-rotation baselines, not a new addressing algorithm or verified target layout.",
    "Full windows repeated by output geometry; boundary validity and overlap reuse are excluded.",
    "Independent bank addresses and arbitrary bank-to-repack-buffer routing are assumed.",
    "Reordered phases need a whole-window word buffer; its routing/control is not free.",
    "A 256-byte bus limits readout to 128 sixteen-bit words, also with 256 banks.",
    "Packing=2 is a conditional eight-bit representation; packing=4 needs an unconfirmed four-bit compute mode.",
    "Quantization validity, scale/continuation metadata and ownership are not evaluated.",
    "No producer/read overlap, 512-row residency, output cadence, real traffic, latency or energy proof.",
    "Profile denominator is convolution MACs of decode paths, not the complete generative network or energy.",
]


def profile_rows(path):
    payload = path.read_bytes()
    document = json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)
    source = dict(file=path.name, sha256=hashlib.sha256(payload).hexdigest())
    rows = []
    for index, op in enumerate(document["geometry"]["convolution_calls"]):
        extra = (1,) if op["dimensions"] == 2 else ()
        kernel, dilation = extra + tuple(op["kernel"]), extra + tuple(op["dilation"])
        c, n = op["channels"], op["outputs"]
        for banks in (128, 256):
            for packing in (1, 2, 4):
                row = dict(
                    model=document["model"],
                    operator=index,
                    name=op["name"],
                    channels=c,
                    outputs=n,
                    kernel=list(kernel),
                    dilation=list(dilation),
                    banks=banks,
                    packing=packing,
                    macs=op["macs"],
                    source=source,
                    supported=False,
                )
                if op["groups"] != 1 or c % packing:
                    row["reason"] = (
                        "dense groups=1 and whole-word channel packing required"
                    )
                    rows.append(row)
                    continue
                geometry = FeederGeometry(
                    c // packing,
                    op["input_shape"][-1],
                    op["input_shape"][-2],
                    banks=banks,
                    kernel=kernel,
                    dilation=dilation,
                )
                counts = {
                    layout: read_phase_counts(
                        geometry.requests(layout=layout), banks=banks, bus_words=128
                    )
                    for layout in LAYOUTS
                }
                row.update(
                    supported=True,
                    phase_counts=counts,
                    output_points=prod(op["output_shape"][2:]) * op["output_shape"][0],
                    output_panels=ceil(n / 128),
                    bank_word_bytes=2,
                    bus_bytes=256,
                    word_requests=geometry.window_words,
                    whole_window_repack_payload_bytes=2 * geometry.window_words,
                )
                rows.append(row)
    return source, rows


def summarize(rows):
    summaries = []
    for model in sorted({r["model"] for r in rows}):
        for banks in (128, 256):
            for packing in (1, 2, 4):
                subset = [
                    r
                    for r in rows
                    if (r["model"], r["banks"], r["packing"]) == (model, banks, packing)
                ]
                valid = [r for r in subset if r["supported"]]
                affected = [
                    r
                    for r in valid
                    if r["phase_counts"]["kernel-skew"]["reordered"]
                    < r["phase_counts"]["linear"]["reordered"]
                ]
                macs = sum(r["macs"] for r in subset)
                if not valid or macs <= 0:
                    raise ValueError(
                        "a nonempty supported convolution profile is required"
                    )
                values = dict(
                    model=model,
                    banks=banks,
                    packing=packing,
                    convolution_macs=macs,
                    supported_calls=len(valid),
                    total_calls=len(subset),
                    affected_calls=len(affected),
                    affected_mac_fraction=sum(r["macs"] for r in affected) / macs,
                )
                for layout in LAYOUTS:
                    values[layout] = dict(
                        full_window_phases=sum(
                            r["output_points"] * r["phase_counts"][layout]["reordered"]
                            for r in valid
                        ),
                        per_output_panel_phases=sum(
                            r["output_points"]
                            * r["output_panels"]
                            * r["phase_counts"][layout]["reordered"]
                            for r in valid
                        ),
                    )
                values["full_window_phase_reduction"] = (
                    1
                    - values["kernel-skew"]["full_window_phases"]
                    / values["linear"]["full_window_phases"]
                )
                summaries.append(values)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    sources, rows = [], []
    for path in args.profiles:
        source, values = profile_rows(path)
        if source in sources or {r["model"] for r in rows} & {
            r["model"] for r in values
        }:
            parser.error("each model profile must appear once")
        sources.append(source)
        rows.extend(values)
    summary = summarize(rows)
    scripts = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ["banked_feeder.py", "profile_banked_feeder.py"]
    }
    args.output.mkdir(parents=True)
    result = dict(
        schema="conditional-banked-feeder-v1",
        python=platform.python_version(),
        sources=sources,
        source_sha256=scripts,
        limitations=LIMITATIONS,
        rows=rows,
        summary=summary,
    )
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="complete", rows=len(rows), summaries=len(summary))))


if __name__ == "__main__":
    main()
