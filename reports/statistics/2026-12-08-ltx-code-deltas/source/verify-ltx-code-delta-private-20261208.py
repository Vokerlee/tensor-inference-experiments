"""Independent scalar packing/count audit; no model or new source captures."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import source_provenance
from numpy_archive_prefix import read_prefix
from one_sided_post_precision import encode_limit


def widths(values):
    result = []
    for first in range(0, 256, 16):
        group = [int(value) for value in values[first:first + 16]]
        low, high = min(group), max(group)
        result.append(0 if low == high == 0 else max(1, high.bit_length() + 1 if high > 0 else 1,
                                                    (-low - 1).bit_length() + 1 if low < 0 else 1))
    return result


def size(values, sparse):
    w = widths(values)
    bits = 64 + (256 if sparse else 0)
    for g, width in enumerate(w):
        count = sum(int(value) != 0 for value in values[g * 16:g * 16 + 16]) if sparse else 16
        bits += count * width
    return ((bits + 255) // 256) * 32


def encode(values, sparse):
    word, offset = 0, 0

    def write(value, bits):
        nonlocal word, offset
        assert 0 <= value < 1 << bits if bits else value == 0
        word |= value << offset
        offset += bits

    w = widths(values)
    for width in w:
        write(width, 4)
    if sparse:
        for g in range(16):
            write(sum((1 << index) for index, value in enumerate(values[16 * g:16 * g + 16]) if value), 16)
    for g, width in enumerate(w):
        for value in values[16 * g:16 * g + 16]:
            if not sparse or value:
                write(int(value) & ((1 << width) - 1), width)
    return word.to_bytes(((offset + 255) // 256) * 32, "little")


def decode(payload, sparse):
    word = int.from_bytes(payload, "little")
    offset = 0

    def read(bits):
        nonlocal offset
        if offset + bits > len(payload) * 8:
            raise ValueError("truncated bitstream")
        value = (word >> offset) & ((1 << bits) - 1)
        offset += bits
        return value

    w = [read(4) for _ in range(16)]
    if max(w) > 9:
        raise ValueError("invalid signed group width")
    masks = [read(16) for _ in range(16)] if sparse else [65535] * 16
    values = []
    for width, mask in zip(w, masks, strict=True):
        for index in range(16):
            value = read(width) if mask & (1 << index) else 0
            if width and value & (1 << (width - 1)):
                value -= 1 << width
            values.append(value)
    if word >> offset or len(payload) != ((offset + 255) // 256) * 32:
        raise ValueError("noncanonical padding or length")
    return np.array(values, dtype=np.int16)


root = Path.cwd()
ops = root.parents[1] / ".research-local/autonomous-20261205"
paths = [root / "results" / name / "report.json" for name in (
    "ltx-code-delta-32-private-20261208", "ltx-code-delta-128-private-20261208",
    "ltx-delta-group-control-private-20261208")]
reports = [json.loads(path.read_text()) for path in paths]
for report in reports:
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
checks = Counter()
summary = []
for report in reports[:2]:
    total = Counter()
    for operator in report["operators"]:
        for family in operator["families"]:
            before, after = 4, 6
            for row in family["rows"]:
                baseline = 256 if row["baseline_mode"] == "RAW8" else 0
                mode = row["mode"]
                candidate = {"DELTA4": 128, "DELTA6": 192}.get(mode, baseline)
                assert candidate <= baseline
                before += baseline
                after += candidate
            assert before == family["counts"]["baseline_total_bytes"]
            assert after == family["counts"]["candidate_total_bytes"]
            total.update(baseline=before, candidate=after, families=1, rows=16)
    assert total["baseline"] == report["totals"]["baseline_total_bytes"]
    assert total["candidate"] == report["totals"]["candidate_total_bytes"]
    summary.append(dict(tokens=report["tokens_per_cfg_branch"], **total))

for operator, old_operator in zip(reports[2]["operators"], reports[1]["operators"], strict=True):
    assert operator["source_arrays"] == old_operator["source_arrays"]
    path = root / operator["source_arrays"]
    assert digest(path) == operator["source_arrays_sha256"]
    bits, _ = read_prefix(path, "bf16_bits", 2)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    counts = Counter()
    for family, old in zip(operator["families"], old_operator["families"], strict=True):
        branch, start, token = family["cfg_branch"], family["k_start"], family["token_start"]
        q = encode_limit(values[branch, token:token + 16, start:start + 256], 127).codes.astype(np.int16)
        assert hashlib.sha256(q.tobytes()).hexdigest() == old["code_sha256"]
        for r, row in enumerate(family["rows"]):
            raw = dict(RAW8=256, PACKED=size(q[r], False), SPARSE=size(q[r], True))
            assert row["raw_sizes"] == raw
            baseline = min(raw.values()) if old["rows"][r]["baseline_mode"] == "RAW8" else 0
            assert row["baseline_body_bytes"] == baseline
            if row["delta_sizes"] is not None:
                delta = q[r] - q[r - 1]
                delta_sizes = dict(DELTA_PACKED=size(delta, False), DELTA_SPARSE=size(delta, True))
                assert row["delta_sizes"] == delta_sizes
                candidate = min(baseline, *delta_sizes.values())
            else:
                candidate = baseline
            assert row["candidate_body_bytes"] == candidate
            counts.update(rows=1, baseline=baseline, candidate=candidate,
                          delta_rows=int(row["mode"].startswith("DELTA")))
            checks["all_row_body_recounts"] += 1
            # One complete cohort per call/K/CFG: broad deterministic roundtrip scope.
            if token == 0:
                for source in (q[r], q[r] - q[r - 1] if r else q[r]):
                    for sparse in (False, True):
                        payload = encode(source, sparse)
                        assert len(payload) == size(source, sparse)
                        np.testing.assert_array_equal(decode(payload, sparse), source)
                        checks["actual_row_container_roundtrips"] += 1
    assert counts["baseline"] == operator["totals"]["baseline_body_bytes"]
    assert counts["candidate"] == operator["totals"]["candidate_body_bytes"]
    summary.append(dict(step=operator["step"], block=operator["block"], operation=operator["operation"], **operator["totals"]))

# Boundary cases and invalid framing exercise independent bitstream semantics.
for value in (0, -1, 1, -2, 2, -127, 127, -128, 128, -254, 254):
    for sparse in (False, True):
        source = np.full(256, value, dtype=np.int16)
        payload = encode(source, sparse)
        np.testing.assert_array_equal(decode(payload, sparse), source)
        for bad in (payload[:-1], payload + b"\x00", payload[:-1] + bytes([payload[-1] | 128])):
            try:
                decode(bad, sparse)
            except ValueError:
                checks["malformed_container_rejections"] += 1
            else:
                raise AssertionError("invalid framing accepted")
        checks["boundary_container_roundtrips"] += 1

t = reports[2]["totals"]
cost = dict(source_delta_adds=t["delta_reconstructed_scalars"],
            compute_delta_output_adds=t["delta_rows"] * 128 * 32,
            source_products_all_32_n_panels=t["product_requests_per_n_panel"] * 32,
            cohort_decoded_codes_bytes=16 * 256, previous_codes_bytes=256,
            one_k_all_n_weight_bytes=256 * 4096,
            conditional_source_decode_serial_cycles={str(lanes): t["delta_reconstructed_scalars"] // lanes for lanes in (16, 32, 64, 128, 256)},
            assumptions="AllcapturedprojectionsN4096, proposedINT8K256/N128; source decodedcohort reused across32Npanels withpaidstaging/weightservice. Idealarrayissue1sourceproduct/cycle is a comparison unit, not measured targetcycles. Rawgroupdecode, packing, observer and ports are additional; no free pipeline overlap.")
resources = []
for name in ("ltx-delta-inventory-20261208", "ltx-code-delta-32-private-20261208", "ltx-code-delta-128-private-20261208", "ltx-delta-group-control-private-20261208"):
    state = json.loads((ops / (name + "-state.json")).read_text())
    assert state["status"] == "complete" and state["exit_code"] == 0
    profile = [json.loads(line) for line in (ops / (name + ".log")).read_text().splitlines() if line.startswith('{"phase":')][-1]
    events = {key: int(value) for key, value in (line.split() for line in profile["events"].splitlines())}
    assert not any(events.values())
    resources.append(dict(job=name, peak_bytes=int(profile["memory_peak"]), events=events))
modules = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == root / "scripts"})
proof = dict(status="complete", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
             source_payloads=[dict(path=str(path.relative_to(root)), sha256=digest(path)) for path in paths],
             checks=dict(checks), summary=summary, costs=cost, resources=resources)
target = root / "results/ltx-code-delta-audit-private-20261208"
target.mkdir(exist_ok=False)
(target / "report.json").write_text(json.dumps(proof, indent=2) + "\n")
print(json.dumps(dict(status="complete", checks=dict(checks), costs=cost), indent=2))
