"""Bounded integer source-error guard; no receiving-error certificate."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from cache_pair_reference_private_20261208 import encode, errors
from array_evidence_audit import digest
from continuation_codec import encode as encode_cells, quantize
from experiment_evidence import save_report, source_provenance


def norm_interval(original, restored, exponent, fraction_bits):
    words = [value.bfloat16().view(torch.int16).int() & 32767 for value in (original, restored)]
    units = [torch.where((word >> 7) > 0, (word >> 7) - 134, -133) for word in words]
    # Eight-bit significands with <=16unit-exponent gap subtract exactly inFP32,
    # provided there is no overflow; a zero operand subtracts exactly as well.
    exact = (words[0] == 0) | (words[1] == 0) | ((units[0] - units[1]).abs() <= 16)
    magnitude = (restored - original).abs()
    scaled = torch.ldexp(magnitude, fraction_bits - exponent[:, None])
    limit = 1 << fraction_bits
    finite = torch.isfinite(scaled) & torch.isfinite(magnitude)
    safe = exact.all(-1) & finite.all(-1) & (scaled <= limit).all(-1)
    bounded = torch.where(finite & (scaled <= limit), scaled, 0)
    low = torch.floor(bounded).to(torch.int64)
    high = torch.ceil(bounded).to(torch.int64)
    high = torch.where((magnitude > 0) & (bounded == 0), 1, high)
    lower, upper = (low * low).sum(-1), (high * high).sum(-1)
    assert lower.max() <= 128 * limit**2 and upper.max() <= 128 * limit**2
    truth = torch.ldexp(restored.double() - original.double(), -exponent[:, None]).square().sum(-1) * limit**2
    assert torch.all(lower[safe].double() <= truth[safe])
    assert torch.all(upper[safe].double() >= truth[safe])
    return lower.numpy(), upper.numpy(), safe.numpy()


def storage(cells, bits):
    result = 0
    for start in range(0, cells, 16):
        values = bits[start:start + 16]
        size = sum(128 * (6 + int(value)) // 8 for value in values)
        size += 4 * len(values) + (2 * len(values) + 7) // 8 + 4
        result += ((size + 31) // 32) * 32
    return result


torch.set_num_threads(2)
root = Path.cwd()
parent_path = root / "results/wan-pair-predictive-cache-private-20261208/report.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "complete"
out = root / "results/wan-predictive-integer-guard-private-20261208"
out.mkdir(exist_ok=False)
modules = sorted({Path(module.__file__).name for module in tuple(sys.modules.values()) if getattr(module, "__file__", None) and Path(module.__file__).resolve().parent == root / "scripts"})
report = dict(status="running", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
              helper_sha256=digest(Path(__file__).parent / "cache_pair_reference_private_20261208.py"),
              parent_report_sha256=digest(parent_path), operators=[], limitations=[
                  "Knownintervalceil/floorsquarednorm guard, notnewtheorem. CurrentBF16original/restoredvalues, conditionalexactFP32subtraction andPOTnormalization, integerceil/floor+square+sums. Rejectunsafeexponentgap>16/overflow/normalizedmagnitude>1. Subnormalsticky preservesupperbound. ThisFP32arithmeticcontractisnotassumedforanalogbackend.",
                  "Anchor6fixedatbirth; atcurrentB chooseDIRECT6orDELTA2/3/4, fourmodes2bits. SharedFP32residualq8+continuation9bitnormalization suppliesallthreecoarserRNEcodes exactly. CurrentB/P6reference and3candidateerrornormpasses are logicalcosts, notfreecontrollerwork.",
                  "Fractionalerrorbits4/6/8 boundcandidateSSEabove andbaselineSSEbelow percell oncurrentP6POTgrid. F6uses<=20bitnormaccumulator with7bitmagnitudes; softwareusesINT64 forvalidation. AcceptedcellsourceSSEcannotexceedP6 underdeclarednumericalconditions. ThisdoesNOTboundreceivingWerror,changesoferrororientation orfullnetworkquality.",
                  "ReconstructionisFP32anchor+residual thenexplicitBF16view. PacketbudgetsusefixedINT16componentexponents,2bitmode and4Boffset/cohort16,32Balign. Physicalcacheformat/randomaccess/decoder/receivingmaxima andlateRNEconversionremainunimplemented/unpriced. No automaticMMAelision.",
                  "Oldnativecachebirthpairssamplesonly, notchangedP6trajectory/fullcache. No model/weights/newcapture/outputtensorarchive. Originalpairreferencefunctionsreusedverbatimwithhash, allsourceSSEproofsreferlocalcurrentdata.",
              ])
aggregate = defaultdict(Counter)
for original in parent["operators"]:
    path = root / original["source_arrays"]
    assert digest(path) == original["source_arrays_sha256"]
    metadata = json.loads((root / "results" / original["capture"] / "report.json").read_text())
    call = metadata["calls"][original["call"]]
    channels, width = call["input_shape"][1], call["input_shape"][-1]
    with np.load(path, allow_pickle=False) as data:
        source, positions = data["source"][-1, 2:4], data["positions"]
    vectors = []
    for y, x in original["pixel_coordinates"]:
        anchors = [index for index, position in enumerate(positions) if int(position) // width <= y + 1 < int(position) // width + 3 and int(position) % width <= x + 1 < int(position) % width + 3]
        index = anchors[0]
        top, left = divmod(int(positions[index]), width)
        vectors.append(source[:, index].reshape(2, channels, 3, 3)[:, :, y + 1 - top, x + 1 - left])
    a, b = torch.from_numpy(np.stack(vectors, axis=1)).reshape(2, -1, 128).float()
    anchor, _ = encode(a, 6)
    base, base_exponent = encode(b, 6)
    baseline_error = errors(base, b)
    np.testing.assert_array_equal(baseline_error, original["baseline_b6_sse"])
    residual = b - anchor
    shared = encode_cells(residual, group=128, header_format="fp32")
    candidates = {}
    for bits in (2, 3, 4):
        code, exponent = quantize(shared, bits, block=128)
        delta = torch.ldexp(code.float(), exponent)
        direct, _ = encode(residual, bits)
        np.testing.assert_array_equal(delta.numpy(), direct.numpy())
        view = (anchor + delta).bfloat16().float()
        sse = errors(view, b)
        fixed = next(row for row in original["policies"] if row["name"] == f"closed-a6-d{bits}")
        np.testing.assert_array_equal(sse, fixed["b_sse"])
        candidates[bits] = (view, sse)
    operator = {key: original[key] for key in ("capture", "call", "layer", "cells")}
    operator["guards"] = []
    for fraction_bits in (4, 6, 8):
        lower, _, base_safe = norm_interval(b, base, base_exponent, fraction_bits)
        selected = np.full(len(b), 6, np.int32)
        selected_error = baseline_error.copy()
        detail = {}
        for bits in (2, 3, 4):
            _, upper, safe = norm_interval(b, candidates[bits][0], base_exponent, fraction_bits)
            accepted = base_safe & safe & (upper <= lower)
            assert np.all(candidates[bits][1][accepted] <= baseline_error[accepted])
            take = accepted & (selected == 6)
            selected[take] = bits
            selected_error[take] = candidates[bits][1][take]
            detail[str(bits)] = dict(safe_cells=int(safe.sum()), accepted_cells=int(accepted.sum()),
                                     lower_reference=lower.tolist(), upper_candidate=upper.tolist(), safe=safe.tolist())
        counts = Counter(cells=len(b), payload_bytes=storage(len(b), selected),
                         delta_cells=int(np.sum(selected != 6)),
                         logical_residual_candidate_values=len(b) * 128 * 3,
                         logical_squared_error_values=len(b) * 128 * 4)
        counts.update({"mode" + str(bits) + "_cells": int(np.sum(selected == bits)) for bits in (2, 3, 4, 6)})
        assert np.all(selected_error <= baseline_error)
        operator["guards"].append(dict(fraction_bits=fraction_bits, counts=dict(counts),
                                       selected_bits=selected.tolist(), b_sse=selected_error.tolist(), intervals=detail))
        aggregate[str(fraction_bits)].update(counts)
    report["operators"].append(operator)
    save_report(out / "report.json", report)
report.update(status="complete", totals={key: dict(value) for key, value in aggregate.items()})
save_report(out / "report.json", report)
print("COMPLETE", report["totals"], flush=True)
