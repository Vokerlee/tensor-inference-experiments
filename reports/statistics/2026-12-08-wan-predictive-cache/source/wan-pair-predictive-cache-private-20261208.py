"""Local source-quality screen of known closed-loop predictive quantization."""

from collections import Counter
import json
from math import gcd
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import digest
from continuation_codec import encode as encode_cells, quantize
from experiment_evidence import save_report, source_provenance
from winograd_input_encoding import scale_exponents


def encode(values, bits):
    exponent = scale_exponents(values.abs().amax(-1), bits)
    assert exponent.abs().max() < 32768
    code = torch.round(torch.ldexp(values.double(), -exponent[:, None])).int()
    assert code.abs().max() <= (1 << (bits - 1)) - 1
    decoded = torch.ldexp(code.float(), exponent[:, None])
    return decoded, exponent


def errors(decoded, original):
    error = decoded.double() - original.double()
    return (error * error).sum(-1).numpy()


def storage(cells, bits_a, bits_b, predictive=False, adaptive=None):
    total = 0
    for start in range(0, cells, 16):
        count = min(16, cells - start)
        code = 128 * (bits_a + bits_b) * count // 8 if adaptive is None else sum(128 * (bits_a + int(bits)) // 8 for bits in adaptive[start:start + count])
        metadata = 4 * count if predictive else 3 * count
        if adaptive is not None:
            metadata += (3 * count + 7) // 8 + 4
        total += ((code + metadata + 31) // 32) * 32
    return total


torch.set_num_threads(2)
root = Path.cwd()
parent_path = root / "results/wan-cache-code-delta-private-20261208/report.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "complete"
out = root / "results/wan-pair-predictive-cache-private-20261208"
out.mkdir(exist_ok=False)
modules = sorted({Path(module.__file__).name for module in tuple(sys.modules.values())
                  if getattr(module, "__file__", None) and Path(module.__file__).resolve().parent == root / "scripts"})
report = dict(status="running", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
              parent_report_sha256=digest(parent_path), operators=[], limitations=[
                  "KnownDPCM/closed-loop scalarprediction, notnewidentity. Reuseoriginalfirst/mid/lastlayer/occurrence sourcegatecalls; LASTtemporalpair/LASTtwoactualcurrentframes, whicharethecachebirthpair fornativeT>=2. Spatialpaddingexcluded/deduplicated. NativeT1/cache-rebasecaseuntested.",
                  "AnchorprecisionfixedBEFOREfutureframe; closedloopresidual usescurrentxB minusDECODEDanchorA, notunavailableoriginalanchor. Openloopcomparison retainsoriginalA OFFLINEonly. Allquantizers currentcellPOT/RNE, nofitting/calibration/MMA.",
                  "ResidualformedFP32, quantizedoncurrentresidualrange, decodedFP32add thenBF16castasexplicitconsumer-viewboundary. ScalesINT16/POTpercomponent, notassumedclass12forFP32residual. Sourcequalityonly, notreceivingW7/pathchoices/fullnetworkquality.",
                  "Fixedpair bytebudgetsusecohort16/32Balign, independentpairtwo12bitclassheaders, predictivepairtwoINT16exponents. Fixedwidthsdeclaredperpolicy; adaptiveanchor6 plusDIRECT6/DELTA2/3/4/6/8 has3bitmode/cell and4Boffset/cohort. Budget isnotserializedphysicalcacheformat, ports orenergy.",
                  "AdaptiveguardcomparescurrentBcellsourceSSE withindependentP6 afterBF16view, fixedanchor6matchesP6A. Fivecandidatequantizations+SSEreductions/currentP6reference arechargedlogicalwork; nohardware-equivalentFP64decisionclaim. SourceL2guard isNOTreceivingoutput/error-direction/taskguard.",
                  "Currentnativebaselineinputs, notchangedP6trajectory. No models/weights/newcapture/outputtensorarchives. Localrate/error curves donotproveglobalcachefit ornovelty. Predictorstate/readaccess/reset/alignment costsstillneedfiniteimplementation.",
              ])
save_report(out / "report.json", report)
for original in parent["operators"]:
    metadata = json.loads((root / "results" / original["capture"] / "report.json").read_text())
    call = metadata["calls"][original["call"]]
    path = root / original["source_arrays"]
    assert digest(path) == original["source_arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        source, positions = data["source"][-1, 2:4], data["positions"]
    channels = call["input_shape"][1]
    height, width = call["input_shape"][-2:]
    assert gcd(128, channels) == 128 and call["input_shape"][2] >= 2
    windows = source.reshape(2, len(positions), channels, 3, 3)
    pixels = {}
    for row, position in enumerate(positions):
        y, x = divmod(int(position), width)
        for dy in range(3):
            for dx in range(3):
                yy, xx = y + dy - 1, x + dx - 1
                if 0 <= yy < height and 0 <= xx < width:
                    value = windows[:, row, :, dy, dx]
                    if (yy, xx) in pixels:
                        np.testing.assert_array_equal(pixels[yy, xx], value)
                    else:
                        pixels[yy, xx] = value.copy()
    keys = sorted(pixels)
    values = torch.from_numpy(np.stack([pixels[key] for key in keys], axis=1)).float()
    values = values.reshape(2, -1, 128)
    a, b = values
    cells = len(a)
    references = {bits: [encode(value, bits)[0] for value in (a, b)] for bits in (2, 3, 4, 5, 6, 8)}
    # Reproduce the existing P6 code grid, not a newly tuned normalization.
    encoded = encode_cells(values.bfloat16().reshape(1, -1), group=128, header_format="class12")
    reference_codes, exponents = quantize(encoded, 6, block=128)
    restored = torch.ldexp(reference_codes.float().reshape(2, cells, 128), exponents.reshape(2, cells, 1))
    np.testing.assert_array_equal(restored.numpy(), torch.stack(references[6]).numpy())
    baseline_a, baseline_b = errors(references[6][0], a), errors(references[6][1], b)
    operator = {key: original[key] for key in ("capture", "call", "layer", "source_arrays", "source_arrays_sha256")}
    operator.update(cells=cells, unique_pixels=len(keys), pixel_coordinates=[list(key) for key in keys],
                    baseline_a6_sse=baseline_a.tolist(), baseline_b6_sse=baseline_b.tolist(), policies=[])
    for bits in (2, 3, 4, 5, 6, 8):
        e0, e1 = errors(references[bits][0], a), errors(references[bits][1], b)
        operator["policies"].append(dict(name=f"independent{bits}", bytes=storage(cells, bits, bits),
                                           a_sse=e0.tolist(), b_sse=e1.tolist(), total_sse=float(e0.sum() + e1.sum())))
    all_anchor6 = {}
    for bits_a, bits_d in ((6, 2), (6, 3), (6, 4), (6, 6), (6, 8), (4, 2), (4, 3), (4, 4), (4, 6), (3, 3), (3, 2)):
        anchor = references[bits_a][0]
        a_sse = errors(anchor, a)
        for closed in (False, True):
            residual = b - (anchor if closed else a)
            delta, exponent = encode(residual, bits_d)
            before_store = anchor + delta
            view = before_store.bfloat16().float()
            b_sse = errors(view, b)
            if closed:
                residual_error = delta.double() - residual.double()
                subtract_round = residual.double() - (b.double() - anchor.double())
                add_round = before_store.double() - (anchor.double() + delta.double())
                store_round = view.double() - before_store.double()
                np.testing.assert_allclose((view.double() - b.double()).numpy(),
                                           (residual_error + subtract_round + add_round + store_round).numpy(), rtol=0, atol=1e-12)
                if bits_a == 6:
                    all_anchor6[bits_d] = (view, b_sse)
            else:
                anchor_error = anchor.double() - a.double()
                residual_error = delta.double() - residual.double()
                rounds = (residual.double() - (b.double() - a.double())
                          + before_store.double() - (anchor.double() + delta.double())
                          + view.double() - before_store.double())
                np.testing.assert_allclose((view.double() - b.double()).numpy(),
                                           (anchor_error + residual_error + rounds).numpy(), rtol=0, atol=1e-12)
            operator["policies"].append(dict(name=f"{'closed' if closed else 'open'}-a{bits_a}-d{bits_d}",
                                               bytes=storage(cells, bits_a, bits_d, predictive=True),
                                               a_sse=a_sse.tolist(), b_sse=b_sse.tolist(),
                                               total_sse=float(a_sse.sum() + b_sse.sum()),
                                               b_cell_source_sse_not_above_p6=int(np.sum(b_sse <= baseline_b)),
                                               residual_exponent_histogram=dict(Counter(int(value) for value in exponent))))
    selected_bits = np.full(cells, 6, np.int32)
    selected_mode = np.full(cells, "DIRECT6", dtype=object)
    selected_error = baseline_b.copy()
    for bits in (2, 3, 4, 6, 8):
        error = all_anchor6[bits][1]
        accept = (error <= baseline_b) & (selected_mode == "DIRECT6") & (bits < 6)
        selected_bits[accept] = bits
        selected_mode[accept] = "DELTA" + str(bits)
        selected_error[accept] = error[accept]
    assert np.all(selected_error <= baseline_b)
    operator["policies"].append(dict(name="current-cell-source-guard-anchor6", bytes=storage(cells, 6, 0, predictive=True, adaptive=selected_bits),
                                       a_sse=baseline_a.tolist(), b_sse=selected_error.tolist(),
                                       total_sse=float(baseline_a.sum() + selected_error.sum()),
                                       selected_modes=selected_mode.tolist(), selected_bits=selected_bits.tolist(),
                                       logical_residual_candidate_values=cells * 128 * 5,
                                       logical_current_p6_values=cells * 128,
                                       logical_error_reductions=cells * 6))
    report["operators"].append(operator)
    save_report(out / "report.json", report)
    print("PAIR_CACHE", original["capture"], original["call"], cells,
          {row["name"]: [row["bytes"], row["total_sse"]] for row in operator["policies"] if row["name"] in ("independent6", "independent3", "closed-a4-d2", "closed-a6-d4", "current-cell-source-guard-anchor6")}, flush=True)
report["status"] = "complete"
save_report(out / "report.json", report)
print("COMPLETE", len(report["operators"]), flush=True)
