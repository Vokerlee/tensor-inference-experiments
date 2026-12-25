"""Cross the recorded weight and activation interventions, preserving input order."""

import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path
import struct
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1] / "reports" / "statistics"
VISION = ROOT / "2026-12-04-code-budget-vision"
FIXED = ROOT / "2026-12-04-code-budget-fixed-weights"
PREFIX = "cpu-codebudget-convnextv2-"
INPUTS, CLASSES, LAYERS = 100, 1000, 36
RUNS = {
    "controls100": "e17635d6ac1d4ea9344272c6ff79e996205701b7b5eac57ba0d8c6a7c1e711e1",
    "phase100": "e7ca79dee329a362291e04982691ef50dcee6ca7a628a30c330213ba5ca6621e",
    "guarded100": "6e78ce9c97f79039a101cecccf1d73bfd2b914767b6ac572fe1894e919837b0a",
    "w8-100-r1": "02869febf4e4578e255bf35c30465b4f7fdd576d0f6518d748c1299c7245ef6b",
}
POLICIES = {
    "fine8": "controls100",
    "uniform4": "guarded100",
    "uniform6": "controls100",
    "phase4-1of12": "phase100",
    "phase6-2of3": "phase100",
    "budget4-t2": "guarded100",
    "budget4-t3": "guarded100",
    "budget6-t4": "guarded100",
}


def directory(run):
    base = FIXED if run.startswith("w8") else VISION
    return base / f"{PREFIX}{run}-20261204"


def campaigns():
    reports = {}
    for run, digest in RUNS.items():
        raw = (directory(run) / "report.json.gz").read_bytes()
        assert sha256(raw).hexdigest() == digest
        report = json.loads(gzip.decompress(raw))
        assert report["status"] == "complete"
        reports[run] = report
    reference = reports["controls100"]
    for run, report in reports.items():
        for key in ("checkpoint", "eligible_layers"):
            assert report[key] == reference[key], (run, key)
        for key in ("manifest", "preprocessing"):
            assert report["dataset"][key] == reference["dataset"][key], (run, key)
        assert len(report["eligible_layers"]) == LAYERS
        assert report["settings"]["group"] == 256
    return reports


def member(archive, name, dtype, shape):
    with archive.open(name + ".npy") as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        length = int.from_bytes(stream.read(2), "little")
        attrs = ast.literal_eval(stream.read(length).decode("latin1"))
        assert attrs == dict(descr=dtype, fortran_order=False, shape=shape), attrs
        data = stream.read()
        return data


def case_file(reports, run, name):
    record, = (c for c in reports[run]["cases"] if c["case"] == name)
    assert record["status"] == "complete"
    # Deduplicated r1 outputs are stored at the first-run path. Only r1 metadata
    # authorizes these bytes. Never use the first-run prepared weight member.
    candidates = ["w8-100"] if run == "w8-100-r1" else [run]
    if name == "original":
        candidates.append("controls100")
    path = next(directory(v) / (name + ".npz") for v in candidates
                if (directory(v) / (name + ".npz")).is_file())
    assert sha256(path.read_bytes()).hexdigest() == record["arrays_sha256"]
    return path, record["calls"]


def logits(reports, run, name):
    path, _ = case_file(reports, run, name)
    with ZipFile(path) as archive:
        data = member(archive, "logits", "<f4", (INPUTS, CLASSES))
        labels = member(archive, "targets", "<i8", (INPUTS,))
    assert list(struct.unpack(f"<{INPUTS}q", labels)) == [
        item["target"] for item in reports[run]["dataset"]["manifest"]
    ]
    return list(struct.iter_unpack(f"<{CLASSES}f", data))


def packed(archive, index, call):
    groups = call["groups"]
    data = member(archive, f"coarse_{index:05d}", "|u1", ((groups + 7) // 8,))
    mask = int.from_bytes(data, "little")
    assert mask >> groups == 0 and mask.bit_count() == call["coarse_groups"]
    assert call["prune_groups"] == 0
    return mask


def payload_mask(rows, width):
    """Select the short last K group in each row, or none for full rows."""
    count = (width + 255) // 256
    if width % 256 == 0:
        return 0
    return ((1 << (rows * count)) - 1) // ((1 << count) - 1) << (count - 1)


def paired_masks(reports, name):
    old_path, old = case_file(reports, POLICIES[name], name)
    new_path, new = case_file(reports, "w8-100-r1", name)
    assert len(old) == len(new) == INPUTS * LAYERS
    with ZipFile(old_path) as first, ZipFile(new_path) as second:
        for index, (left, right) in enumerate(zip(old, new, strict=True)):
            for key in ("input_index", "layer", "rows", "K", "N", "groups"):
                assert left[key] == right[key], (key, index)
            assert left["input_index"] == index // LAYERS
            assert left["layer"] == reports["controls100"]["eligible_layers"][index % LAYERS]
            a, b = packed(first, index, left), packed(second, index, right)
            if index % LAYERS == 0 or not name.startswith("budget"):
                assert a == b
            yield left, a, b


def cross_masks(reports, name):
    summary = Counter()
    layers = {}
    for call, a, b in paired_masks(reports, name):
        rows, width, outputs = call["rows"], call["K"], call["N"]
        short = payload_mask(rows, width)
        stats = Counter(groups=call["groups"], changed_calls=int(a != b),
                        total_macs=rows * width * outputs)
        for key, mask in (("lost", a & ~b), ("gained", b & ~a), ("both", a & b)):
            values = 256 * mask.bit_count() - (-width % 256) * (mask & short).bit_count()
            stats[key] = mask.bit_count()
            stats[key + "_macs"] = values * outputs
        assert stats["lost_macs"] + stats["both_macs"] == call["coarse_logical_macs"]
        summary.update(stats)
        layers.setdefault(call["layer"], Counter()).update(stats)
    lost, gained = summary["lost"], summary["gained"]
    assert summary["total_macs"] == INPUTS * 4161798144
    summary["changed_group_fraction"] = (lost + gained) / summary["groups"]
    summary["changed_mac_fraction"] = (
        summary["lost_macs"] + summary["gained_macs"]
    ) / summary["total_macs"]
    summary["net_group_delta"] = gained - lost
    for side, key in (("fp32", "lost"), ("w8", "gained")):
        summary[side + "_share_model"] = (
            summary[key + "_macs"] + summary["both_macs"]
        ) / (INPUTS * 4455531264)
    return dict(total=summary, by_layer=layers)


def subtract(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def squared(x):
    return fsum(v * v for v in x)


def winner(x):
    return max(range(len(x)), key=x.__getitem__)


def factorial(original, weight, activation, joint, labels):
    rows = []
    for y, w, a, j, target in zip(original, weight, activation, joint, labels, strict=True):
        base, before, after = subtract(w, y), subtract(a, y), subtract(j, w)
        interaction = subtract(after, before)
        predicted = [u + v for u, v in zip(w, before, strict=True)]
        rows.append(dict(
            original2=squared(y), weight2=squared(base), before2=squared(before),
            after2=squared(after), joint2=squared(subtract(j, y)),
            interaction2=squared(interaction), transfer_cross=fsum(
                t * d for t, d in zip(before, after, strict=True)
            ),
            top1=list(map(winner, (y, w, a, j, predicted))), label=target,
        ))
    totals = {key: fsum(r[key] for r in rows) for key in rows[0]
              if key not in ("top1", "label")}
    tops = [row["top1"] for row in rows]
    b, d = totals["before2"], totals["after2"]
    witnesses = []
    for i, t in enumerate(tops):
        if t[3] == t[0]:
            continue
        margins = [z[i][t[0]] - z[i][t[3]] for z in (original, weight, activation, joint)]
        y, w, a, j = margins
        witnesses.append(dict(row=i, classes=[t[0], t[3]], margins=margins,
                              additive=w + a - y, interaction=j - w - a + y))
    return dict(
        witnesses=witnesses,
        interaction_over_original=sqrt(totals["interaction2"] / totals["original2"]),
        interaction_over_actual_increment=sqrt(totals["interaction2"] / d),
        activation_effect_cosine=totals["transfer_cross"] / sqrt(b * d),
        closer_to_native_than_weights_only=sum(r["joint2"] < r["weight2"] for r in rows),
        smaller_increment_on_w8=sum(r["after2"] < r["before2"] for r in rows),
        top1_correct=[sum(t[i] == target for t, target in zip(tops, labels, strict=True))
                      for i in range(5)],
        top1_additive_misses=[i for i, t in enumerate(tops) if t[3] != t[4]],
        top1_both_single_preserve_joint_changes=[
            i for i, t in enumerate(tops) if t[0] == t[1] == t[2] != t[3]
        ],
        totals=totals, rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = campaigns()
    labels = [v["target"] for v in reports["controls100"]["dataset"]["manifest"]]
    original = logits(reports, "controls100", "original")
    assert original == logits(reports, "w8-100-r1", "original")
    weight = logits(reports, "w8-100-r1", "weights8")
    summary, details = {}, {}
    for name, run in POLICIES.items():
        response = factorial(original, weight, logits(reports, run, name),
                             logits(reports, "w8-100-r1", name), labels)
        masks = cross_masks(reports, name)
        details[name] = dict(rows=response.pop("rows"), layers=masks["by_layer"])
        summary[name] = dict(**response, masks=masks["total"])
    args.output.write_text(json.dumps(dict(summary=summary, details=details, runs=RUNS),
                                      allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
