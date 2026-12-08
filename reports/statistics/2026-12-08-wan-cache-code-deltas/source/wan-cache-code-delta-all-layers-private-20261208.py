"""Bounded exact-code compression gate on existing native Wan window samples."""

from collections import Counter, defaultdict
from math import gcd
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import digest
from continuation_codec import encode as encode_cells, quantize
from continuation_grid import ProducerCells
from experiment_evidence import save_report, source_provenance
from packed_causal_frame import PackedFrame, compress, unpack_signed
from range_class_headers import unpack12


def container(values, sparse):
    groups = values.reshape(-1, 16)
    low, high = groups.min(axis=1), groups.max(axis=1)
    widths = np.zeros(len(groups), np.int16)
    for bits in range(7, 0, -1):
        widths[(low >= -(1 << (bits - 1))) & (high < (1 << (bits - 1)))] = bits
    widths[(low == 0) & (high == 0)] = 0
    active = np.count_nonzero(groups, axis=1) if sparse else np.full(len(groups), 16)
    bits = int(np.sum(widths * active)) + len(groups) * (20 if sparse else 4)
    return ((bits + 255) // 256) * 32


def selected_calls(parent):
    by_layer = defaultdict(list)
    for index, call in enumerate(parent["calls"]):
        if "arrays" in call and call["layer"].endswith((".conv1", ".conv2")):
            by_layer[call["layer"]].append(index)
    layers = list(by_layer)
    chosen = []
    for layer_index in range(len(layers)):
        calls = by_layer[layers[layer_index]]
        for occurrence in sorted({0, len(calls) // 2, len(calls) - 1}):
            chosen.append(calls[occurrence])
    return chosen


def cells_from_windows(call, source, positions):
    channels = call["input_shape"][1]
    height, width = call["output_shape"][-2:]
    history = call["cache_shape"]
    left_pad = 2 - (0 if history is None else history[2])
    assert 0 <= left_pad <= 2 and call["input_shape"][0] == 1
    values = {}
    duplicate_pixels = 0
    windows = source[0].reshape(4, len(positions), channels, 3, 3)
    for frame in range(4):
        if frame < left_pad:
            assert not np.any(windows[frame])
            continue
        for index, position in enumerate(positions):
            y, x = divmod(int(position), width)
            for dy in range(3):
                for dx in range(3):
                    yy, xx = y + dy - 1, x + dx - 1
                    vector = windows[frame, index, :, dy, dx]
                    if not (0 <= yy < height and 0 <= xx < width):
                        assert not np.any(vector)
                        continue
                    key = (frame, yy, xx)
                    if key in values:
                        np.testing.assert_array_equal(values[key], vector)
                        duplicate_pixels += 1
                    else:
                        values[key] = vector.copy()
    keys = sorted(values)
    return keys, np.stack([values[key] for key in keys]), duplicate_pixels


def sequences(keys, channel_cells, axis):
    groups = defaultdict(list)
    for row, (time, y, x) in enumerate(keys):
        for cell in range(channel_cells):
            key, position = ((time, y, cell), x) if axis == "horizontal" else ((y, x, cell), time)
            groups[key].append((position, row * channel_cells + cell))
    for key, positions in groups.items():
        run = []
        previous = None
        for position, row in sorted(positions):
            if run and (position != previous + 1 or len(run) == 16):
                yield key, run
                run = []
            run.append((position, row))
            previous = position
        if run:
            yield key, run


def analyze(q, headers, keys, channel_cells, group, axis):
    families = []
    total = Counter()
    for key, run in sequences(keys, channel_cells, axis):
        counts = Counter(source_cells=len(run), episodes=1,
                         a_mode_bytes=(3 * len(run) + 7) // 8,
                         b_mode_bytes=(2 * len(run) + 7) // 8,
                         candidate_mode_bytes=(3 * len(run) + 7) // 8)
        rows = []
        previous = None
        for position, index in run:
            code = q[index]
            raw = dict(RAW6=group * 6 // 8, PACKED=container(code, False), SPARSE=container(code, True))
            best = min(raw, key=raw.get)
            a_mode = b_mode = best
            a_body = b_body = raw[best]
            if not np.any(code):
                a_mode, a_body = "ZERO", 0
            elif previous is not None and np.array_equal(code, previous):
                a_mode = b_mode = "REPEAT+"
                a_body = b_body = 0
            elif previous is not None and np.array_equal(code, -previous):
                a_mode, a_body = "REPEAT-", 0
            candidate_mode, final = a_mode, a_body
            delta_sizes = None
            delta_peak = None
            if previous is not None and a_body:
                delta = code - previous
                delta_peak = int(np.abs(delta).max())
                delta_sizes = dict(DELTA_PACKED=container(delta, False), DELTA_SPARSE=container(delta, True))
                choice = min(delta_sizes, key=delta_sizes.get)
                if delta_sizes[choice] < final:
                    candidate_mode, final = choice, delta_sizes[choice]
                    np.testing.assert_array_equal(previous + delta, code)
            counts["plain_code_bytes"] += raw["RAW6"]
            counts["a_body_bytes"] += a_body
            counts["b_body_bytes"] += b_body
            counts["candidate_body_bytes"] += final
            counts["zero_cells"] += int(a_mode == "ZERO")
            counts["repeat_cells"] += int(a_mode.startswith("REPEAT"))
            counts["delta_cells"] += int(candidate_mode.startswith("DELTA"))
            counts[candidate_mode + "_cells"] += 1
            rows.append(dict(position=position, cell_index=index, cached_header=int(headers[index]),
                             code_sha256=hashlib.sha256(code.tobytes()).hexdigest(),
                             maximum_code=int(np.abs(code).max()), delta_max_abs=delta_peak,
                             raw_sizes=raw, delta_sizes=delta_sizes, a_mode=a_mode,
                             b_mode=b_mode, mode=candidate_mode, a_body_bytes=a_body,
                             b_body_bytes=b_body, candidate_body_bytes=final))
            previous = code
        families.append(dict(key=list(key), rows=rows, counts=dict(counts)))
        total.update(counts)
    assert total["source_cells"] == len(q)
    total["class12_header_bytes"] = ((len(q) + 1) // 2) * 3
    for mode in ("a", "b", "candidate"):
        total[mode + "_total_bytes"] = total[mode + "_body_bytes"] + total[mode + "_mode_bytes"] + total["class12_header_bytes"]
    total["plain_total_bytes"] = total["plain_code_bytes"] + total["class12_header_bytes"]
    # An optimistic whole-call comparison control, not a causal hardware selector.
    total["strong_baseline_total_bytes"] = min(total[mode + "_total_bytes"] for mode in ("a", "b", "plain"))
    total["incremental_bytes_saved"] = total["strong_baseline_total_bytes"] - total["candidate_total_bytes"]
    return dict(axis=axis, totals=dict(total), families=families)


torch.set_num_threads(2)
root = Path.cwd()
out = root / "results/wan-cache-code-delta-all-layers-private-20261208"
out.mkdir(exist_ok=False)
operator_log = out / "operators.jsonl"
modules = sorted({Path(module.__file__).name for module in tuple(sys.modules.values())
                  if getattr(module, "__file__", None) and Path(module.__file__).resolve().parent == root / "scripts"})
report = dict(status="running", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
              selected_calls=[], operators=[], limitations=[
                  "OldnativeWan windows fromtwo shortclips andlongvtest; firsttemporalpaironly. SelectALLsampledlayers andfirst/mid/lastoccurrence perlayer withoutlookingatcompression. No models/weights/newcapture/outputarchive.",
                  "Excludeactualimplicitspatial/temporalpadding anddeduplicateoverlappingwindowpixels bytruecoordinates. Native4frame/3x3window contextonly; horizontalrunsstopatgaps/16cells; temporalrunsuseactualconsecutiveframeindices. No pseudo-neighborsbetweenfaranchors/calls.",
                  "ExactexistingP6cachegrid: continuation-codecquantize6/groupgcd128C, cachedclass12rewrite fromPackedFrame.compress. IndependentFP64directRNEoracleallcodes andnative-carrier unpackmatch. Preservecurrentclassheadersforeachcell evenifcode repeats/changes scale. No localquantizerretuning.",
                  "BaselineA ZERO/RAW6/PACKED/SPARSE/REPEAT+/- has3bitmodes; baselineB RAW6/PACKED/SPARSE/REPEAT+ has2bitmodes, zero/opposite casesfallbackrawcontainers. Bothuniversallyvalid. CandidateA addsDELTA_PACKED/SPARSE for8modes3bits. Strongestcontrol optimisticmin(plainP6,A,B) overWHOLEcall, nofreeclaimofcausalformatselection.",
                  "Dense/sparse16valuegroup4bitwidthheaders, sparse16bitnonzero masks; eachsourcecellbody32Baligned. Modebytesroundedpernaturalrun; cachedclass12headersgloballypackedacrosssamplecells. FixedplainP6codeskeeporiginalbitpack, noartificialpercellpadding. AllmethodskeepSAMEcodes/headers.",
                  "Sourceformatcompressiononly: nodecision/receivingGEMM, no automaticmatrixelisionorlowerarraybitwidth. Decodeprefix/state/ports/randomaccess/encoder andphysicalmemorycost unpaid. No fullcachefit/traffic/energy/newnovelty claim.",
                  "Sourcewindowscomeoriginalnativebaseline, notactualchangedP6trajectory. Localcompressibilitydoesnotestablishwholecachelayout/capacity orqualityonmodifiedgeneration. No fullframecoveragefromduplicatedsamples.",
              ])
save_report(out / "report.json", report)
totals = defaultdict(Counter)
for name in ("wan-real-video-capture-20261201", "wan-heldout-vtest-capture-20261201", "wan-long-vtest-capture-20261201"):
    parent_path = root / "results" / name / "report.json"
    parent = json.loads(parent_path.read_text())
    assert parent["status"] == "complete" and parent["capture_matches_native"]
    chosen = selected_calls(parent)
    report["selected_calls"].append(dict(capture=name, parent_sha256=digest(parent_path), calls=chosen))
    for index in chosen:
        call = parent["calls"][index]
        path = parent_path.parent / call["arrays"]
        assert digest(path) == call["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            source, positions = data["source"], data["positions"]
        keys, values, duplicates = cells_from_windows(call, source, positions)
        typed = torch.from_numpy(values).to(torch.bfloat16)
        assert np.array_equal(typed.float().numpy(), values)
        group = gcd(128, values.shape[-1])
        assert group == 128
        encoded = encode_cells(typed.reshape(1, -1), group=group, header_format="class12")
        codes, exponents = quantize(encoded, 6, block=group)
        q = codes.reshape(-1, group).numpy().astype(np.int16)
        direct = torch.round(torch.ldexp(typed.double().reshape(-1, group), -exponents.flatten()[:, None]))
        np.testing.assert_array_equal(q, direct.numpy())
        frame = ProducerCells(encoded.codes.reshape(-1, group), encoded.continuation.reshape(-1, group // 8),
                              encoded.headers.packed.flatten(), (1, group, len(q), 1, 1), group)
        packed = compress(frame, 6)
        assert isinstance(packed, PackedFrame)
        np.testing.assert_array_equal(unpack_signed(packed.codes, 6, len(q) * group).reshape(-1, group).numpy(), q)
        headers = unpack12(packed.headers, len(q)).numpy()
        operator = dict(capture=name, call=index, layer=call["layer"],
                        source_arrays=str(path.relative_to(root)), source_arrays_sha256=call["arrays_sha256"],
                        input_shape=call["input_shape"], cache_shape=call["cache_shape"],
                        group=group, unique_pixels=len(keys), duplicate_pixels_removed=duplicates,
                        pixel_coordinates=[list(key) for key in keys],
                        cached_headers_sha256=hashlib.sha256(headers.tobytes()).hexdigest(),
                        direct_rne_code_values_checked=q.size, packed_code_values_checked=q.size,
                        axes=[])
        for axis in ("horizontal", "temporal"):
            result = analyze(q, headers, keys, values.shape[-1] // group, group, axis)
            totals[axis].update(result["totals"])
            operator["axes"].append(result)
        with operator_log.open("a") as stream:
            stream.write(json.dumps(operator, separators=(",", ":")) + "\n")
        summary = {key: value for key, value in operator.items() if key != "axes"}
        summary["axis_totals"] = {result["axis"]: result["totals"] for result in operator["axes"]}
        report["operators"].append(summary)
        save_report(out / "report.json", report)
        print("WAN_CACHE_DELTA", name, index, call["layer"], len(q),
              {result["axis"]: result["totals"]["incremental_bytes_saved"] for result in operator["axes"]}, flush=True)
report.update(status="complete", totals={key: dict(value) for key, value in totals.items()},
              operator_records=dict(path=str(operator_log.relative_to(root)), sha256=digest(operator_log), records=len(report["operators"])))
save_report(out / "report.json", report)
print("TOTAL", report["totals"], flush=True)
