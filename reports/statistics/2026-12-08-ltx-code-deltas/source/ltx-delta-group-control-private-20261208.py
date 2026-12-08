"""Stronger lossless sub-group controls on the unchanged LTX code grids."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from numpy_archive_prefix import read_prefix
from one_sided_post_precision import encode_limit


def container(values, sparse):
    groups = values.reshape(-1, 16)
    minimum = groups.min(axis=1)
    maximum = groups.max(axis=1)
    widths = np.zeros(len(groups), dtype=np.int16)
    for bits in range(9, 0, -1):
        fit = (minimum >= -(1 << (bits - 1))) & (maximum < (1 << (bits - 1)))
        widths[fit] = bits
    widths[(minimum == 0) & (maximum == 0)] = 0
    assert np.all((widths > 0) | np.all(groups == 0, axis=1))
    active = np.count_nonzero(groups, axis=1) if sparse else np.full(len(groups), 16)
    bits = int(np.sum(active * widths)) + len(groups) * (20 if sparse else 4)
    return ((bits + 255) // 256) * 32


root = Path.cwd()
out = root / "results/ltx-delta-group-control-private-20261208"
out.mkdir(exist_ok=False)
parent_path = root / "results/ltx-code-delta-128-private-20261208/report.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "complete"
modules = sorted({Path(m.__file__).name for m in tuple(sys.modules.values())
                  if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == root / "scripts"})
report = dict(status="running", **source_provenance(root, modules),
              prototype_sha256=digest(Path(__file__)), parent_report_sha256=digest(parent_path),
              operators=[], limitations=[
                  "Same12 oldLTX calls and all128consecutive rows perCFGbranch, samecurrentK256 RNE127codes,16row resets. No newmodel/weights/capture/receivingproducts/outputarchive.",
                  "Strong raw code containers use independent16value signed widths0..8 with4bit headers; sparse variant adds16bit mask/group and stores only nonzeros. Exact signed widths, not lossy requantization. Both body formats32B aligned including pergroup headers/masks. No claimed replica of published DPRed datapath.",
                  "Baseline hasZERO,RAW8,PACKED,SPARSE,REPEAT+,REPEAT- (sixmodes/3bits). Candidate addsDELTA_PACKED,DELTA_SPARSE (eightmodes/3bits), signedwidths0..9. Separate olderfourmodebaseline2bits repriced too. Candidatechoosesdelta onlyifstrictlysmallerthan bestsame-rowbaselinebody. Allrowmodes kept.",
                  "Counts are logical source containers, not measured SRAMtransactions or energy. Dynamic packing/observer/decode/routing and current row quantizer cost are not measured. Groupwidth/mask selection is established hardware prior, differential arithmetic also established.",
                  "Local-decode route addsKvalueprefix reconstruction once per source row and outputs original q toordinary8bitMMA forALLN; no outputprefix orresultaddition. Differential-compute route instead adds128outputprefix lanes PERNpanel/deltarow and needsraw integer product semantics. Both stilloneproduct pernonrepeat row; no extra onlineGEMM.",
                  "No fullnetwork quality, native receiver, physical transaction compression, finite pipeline or energy claim. Token contiguity is not a proved spatial/frame-neighbor order; no crossingCFG boundaries.",
              ])
save_report(out / "report.json", report)
total = Counter()
for original in parent["operators"]:
    path = root / original["source_arrays"]
    assert digest(path) == original["source_arrays_sha256"]
    bits, _ = read_prefix(path, "bf16_bits", 2)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    operator = {key: original[key] for key in ("capture", "source_arrays", "source_arrays_sha256", "step", "block", "operation", "input_shape")}
    operator["families"] = []
    counts = Counter()
    for old in original["families"]:
        branch, start, token = old["cfg_branch"], old["k_start"], old["token_start"]
        q = encode_limit(values[branch, token:token + 16, start:start + 256], 127).codes.astype(np.int16)
        assert hashlib.sha256(q.tobytes()).hexdigest() == old["code_sha256"]
        family = dict(cfg_branch=branch, k_start=start, token_start=token, rows=[])
        c = Counter(source_rows=16, episodes=1, baseline_mode_bytes=6,
                    candidate_mode_bytes=6, original_mode_bytes=4)
        for r, code in enumerate(q):
            oldrow = old["rows"][r]
            original_body = 256 if oldrow["baseline_mode"] == "RAW8" else 0
            base_mode, size = oldrow["baseline_mode"], original_body
            raw_sizes = dict(RAW8=256, PACKED=container(code, False), SPARSE=container(code, True))
            if original_body:
                base_mode = min(raw_sizes, key=raw_sizes.get)
                size = raw_sizes[base_mode]
            mode, final = base_mode, size
            delta_sizes = None
            if r and original_body:
                delta = code - q[r - 1]
                delta_sizes = dict(DELTA_PACKED=container(delta, False), DELTA_SPARSE=container(delta, True))
                best = min(delta_sizes, key=delta_sizes.get)
                if delta_sizes[best] < final:
                    mode, final = best, delta_sizes[best]
                    np.testing.assert_array_equal(q[r - 1] + delta, code)
            c["original_body_bytes"] += original_body
            c["baseline_body_bytes"] += size
            c["candidate_body_bytes"] += final
            c["delta_rows"] += int(mode.startswith("DELTA"))
            c["delta_reconstructed_scalars"] += 256 * int(mode.startswith("DELTA"))
            c["product_requests_per_n_panel"] += int(original_body > 0)
            c["zero_rows"] += int(base_mode == "ZERO")
            c["repeat_rows"] += int(base_mode.startswith("REPEAT"))
            c[mode + "_rows"] += 1
            family["rows"].append(dict(token=token + r, baseline_mode=base_mode, mode=mode,
                                       raw_sizes=raw_sizes, delta_sizes=delta_sizes,
                                       original_body_bytes=original_body, baseline_body_bytes=size,
                                       candidate_body_bytes=final))
        for prefix in ("original", "baseline", "candidate"):
            c[prefix + "_total_bytes"] = c[prefix + "_body_bytes"] + c[prefix + "_mode_bytes"]
        c["incremental_bytes_saved"] = c["baseline_total_bytes"] - c["candidate_total_bytes"]
        family["counts"] = dict(c)
        operator["families"].append(family)
        counts.update(c)
    operator["totals"] = dict(counts)
    report["operators"].append(operator)
    total.update(counts)
    save_report(out / "report.json", report)
    print("GROUP_CONTROL", operator["step"], operator["block"], operator["operation"], dict(counts), flush=True)
report.update(status="complete", totals=dict(total))
save_report(out / "report.json", report)
print("TOTAL", dict(total), flush=True)
