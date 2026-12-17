"""Use frozen learned BF16 packet sizes in matched repeated-use controls."""

from dataclasses import replace
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from exact_gap_capacity_certificate import SCALE, optimize
from exact_operand_gap import Gap, RAW_BYTES, Service, menus, minimum


PARENT = Path(__file__).resolve().parents[1] / "reports/statistics/2026-12-17-causal-operand-refinement"


def source():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    raw = (PARENT / "evidence.zip").read_bytes()
    digest = sha256(raw).hexdigest()
    archive, = [item for item in manifest["files"] if item["archive"] == "evidence.zip"]
    assert archive["sha256"] == digest and archive["bytes"] == len(raw)
    with ZipFile(BytesIO(raw)) as capsule:
        record = json.loads(gzip.decompress(capsule.read("report.json.gz")))
    return record, digest


def gaps(sizes, release, delay, backing):
    first = []
    tick = 0
    for ready in release:
        tick = max(tick, ready)
        first.append(tick)
        tick += 1
    second_pass = tick + delay
    return tuple(Gap(opening, due, packed, due if backing else None)
                 for index, (opening, packed) in enumerate(zip(first, sizes, strict=True))
                 for due in (second_pass + index,))


def measure(operands, service, cap, modes):
    results = {mode: minimum(menus(operands, service, mode), cap, service) for mode in modes}
    if "both" in results and results["both"]["cost"] is not None:
        assert all(result["cost"] is None or results["both"]["cost"] <= result["cost"]
                   for result in results.values())
    if "both" in results and results["both"]["cost"] is None:
        assert all(result["cost"] is None for result in results.values())
    return results


def conv_controls(captured):
    records = []
    for cohort, lead, (decode, shared), reduction in product(
            captured, (0, 3), ((1, False), (2, False), (2, True)), (64, 128, 256)):
        release = cohort["releases"][:4]
        ordinary = [264 + sum(packet["plain"]) for packet in cohort["operands"][:4]]
        structured = [264 + sum(packet["geometry"]) for packet in cohort["operands"][:4]]
        service = Service(decode=decode, shared=shared)
        operands = gaps(structured, release, lead, True)
        cap = len(operands) * RAW_BYTES - reduction
        results = measure(operands, service, cap, ("refill", "codec", "both"))
        plain = minimum(menus(gaps(ordinary, release, lead, True), service, "both"), cap, service)
        better = results["both"]["cost"]
        assert plain["cost"] is None or (better is not None and better <= plain["cost"])
        row = dict(operator=cohort["operator"], region=cohort["region"], mode=cohort["mode"],
                   cap=cap, lead=lead, shared=shared, decode=decode, gaps=[vars(gap) for gap in operands],
                   results=results, plain=plain["cost"], ordinary=ordinary)
        if lead == 0 and not shared and decode == 2 and reduction == 128:
            cert = optimize(menus(operands, service, "both"), cap, service)
            if better is not None:
                assert not cert["infeasible"] and cert["bound"] <= better * SCALE
            row["certificate"] = cert
        records.append(row)
    return records


def gemm_controls(captured):
    records = []
    for start, lead, reduction, backing in product(range(0, len(captured), 4), (0, 3), (64, 128, 256), (False, True)):
        release = (0, 1, 2, 3)
        ext8 = [row["int8_total"] for row in captured[start:start + 4]]
        ext4 = [row["int4_total"] for row in captured[start:start + 4]]
        profile = Service(decode=2, shared=False)
        cap = 4 * RAW_BYTES - reduction
        assert all(four >= eight for four, eight in zip(ext4, ext8, strict=True))
        controls = {}
        for label, ext, service in (("int8", ext8, profile), ("int4_matched", ext4, profile),
                                    ("int4_fast_control", ext4, replace(profile, decode=1)),
                                    ("int8_fast_control", ext8, replace(profile, decode=1))):
            operands = gaps(ext, release, lead, backing)
            controls[label] = minimum(menus(operands, service, "both"), cap, service)
        for larger, smaller in (("int4_matched", "int8"), ("int4_fast_control", "int8_fast_control")):
            result = controls[larger]["cost"]
            check = controls[smaller]["cost"]
            assert result is None or (check is not None and check <= result)
        records.append(dict(row=start, cap=cap, lead=lead, backing=backing, int8=ext8, int4=ext4, results=controls))
    return records


def study():
    captured, digest = source()
    convolution = conv_controls(captured["convolution"]["records"])
    learned = gemm_controls(captured["int4"]["rows"])
    assert len(convolution) == 540 and len(learned) == 144
    return dict(convolution=convolution, gemm=learned, input_sha256=digest)
