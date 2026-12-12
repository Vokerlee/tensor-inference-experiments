"""Replay every semantic-join value with an independent integer oracle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import semantic_join_oracle as oracle


ROOT = Path(__file__).resolve().parents[1]
INPUT = "reports/statistics/2026-12-01-shared-source-adaptive/decoder-inputs-holdout-20261123/inputs.npz"
INPUT_SHA = "f6c6997829c3afb520c1ee9d7bd9e3e08039208bf5da16c24574e38364bf11a2"
POSITIONS = ((0, 0), (0, 31), (15, 15), (31, 31))
FLAGS = ("raw_box", "exact_max", "complete_update", "mode_only", "header", "data", "joint")
BOUND_NAMES = ("weighted", "cauchy", "combined", "diagnostic")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def words(array):
    require(array.dtype == np.float32, "FP32 evidence required")
    return array.view(np.uint32)


def load(directory, record):
    name = record["arrays"]
    require(Path(name).name == name, "array path escapes result")
    path = directory / name
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == record["sha256"] and len(payload) == record["bytes"],
            "array container changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def gamma(depth):
    numerator, denominator = depth << 149, 2**24 - depth
    low, high = 0, 0x7F7FFFFF
    while low < high:
        mid = (low + high) // 2
        if oracle.units(mid) * denominator >= numerator:
            high = mid
        else:
            low = mid + 1
    return low


def check_gate(candidate, error, arrays, bits):
    """Check every endpoint/gate from exact integer quantities only."""
    rows = len(candidate)
    for key in ("lower", "upper", "bf16_lower", "bf16_upper", "code_lower", "code_upper"):
        require(arrays[key].shape == (rows, 128), "changed gate matrix shape")
    for key in ("amax_lower", "amax_upper", "header_lower", "header_upper", "state_lower",
                "state_upper", "mode_lower", "mode_upper", *FLAGS):
        require(arrays[key].shape == (rows,), "changed gate vector shape")
    require(all(arrays[name].dtype == np.bool_ for name in FLAGS), "gate flags must be bool")
    require(all(arrays[name].dtype == np.int16 for name in
                ("code_lower", "code_upper", "header_lower", "header_upper")), "code/header type changed")
    low, high = words(arrays["lower"]), words(arrays["upper"])
    low_bf16, high_bf16 = words(arrays["bf16_lower"]), words(arrays["bf16_upper"])
    state_low, state_high = words(arrays["state_lower"]), words(arrays["state_upper"])
    for row in range(rows):
        below, above = [], []
        for column in range(128):
            c, e = oracle.units(int(candidate[row, column])), oracle.units(int(error[row, column]))
            l, u = int(low[row, column]), int(high[row, column])
            require(e >= 0 and oracle.units(l) <= c - e and oracle.units(u) >= c + e,
                    "unsound candidate-centred endpoint")
            a, b = oracle.bf16(l), oracle.bf16(u)
            require((a, b) == (int(low_bf16[row, column]), int(high_bf16[row, column])),
                    "BF16 endpoint changed")
            below.append(a)
            above.append(b)
        abs_low = [0 if oracle.units(a) <= 0 <= oracle.units(b)
                   else min(a & 0x7FFFFFFF, b & 0x7FFFFFFF)
                   for a, b in zip(below, above, strict=True)]
        abs_high = [max(a & 0x7FFFFFFF, b & 0x7FFFFFFF)
                    for a, b in zip(below, above, strict=True)]
        a_low, a_high = max(abs_low), max(abs_high)
        require((int(words(arrays["amax_lower"])[row]), int(words(arrays["amax_upper"])[row]))
                == (a_low, a_high), "maximum enclosure changed")
        h_low, h_high = oracle.header(oracle.units(a_low), bits), oracle.header(oracle.units(a_high), bits)
        require((int(arrays["header_lower"][row]), int(arrays["header_upper"][row]))
                == (h_low, h_high), "POT header changed")
        c_low = [oracle.code(value, h_high, bits) for value in below]
        c_high = [oracle.code(value, h_high, bits) for value in above]
        require(arrays["code_lower"][row].tolist() == c_low
                and arrays["code_upper"][row].tolist() == c_high, "endpoint code changed")
        s_low, m_low = oracle.observer(a_low)
        s_high, m_high = oracle.observer(a_high)
        require((int(state_low[row]), int(state_high[row]), int(arrays["mode_lower"][row]),
                 int(arrays["mode_upper"][row])) == (s_low, s_high, m_low, m_high),
                "complete native observer effect changed")
        expected = dict(raw_box=below == above, exact_max=a_low == a_high,
                        complete_update=(s_low, m_low) == (s_high, m_high),
                        mode_only=m_low == m_high, header=h_low == h_high,
                        data=h_low == h_high and c_low == c_high)
        expected["joint"] = expected["data"] and expected["complete_update"]
        require(all(bool(arrays[name][row]) == expected[name] for name in FLAGS), "gate predicate changed")
    return {name: int(arrays[name].sum()) for name in FLAGS}


def source_operands(temporary):
    path = ROOT / INPUT
    require(sha256(path.read_bytes()).hexdigest() == INPUT_SHA, "pinned input changed")
    with np.load(path, allow_pickle=False) as archive:
        source = archive["inputs"]
    require(source.shape == (4, 32, 32, 32), "input shape changed")
    source_words = words(source)
    left = []
    for image in range(4):
        for y, x in POSITIONS:
            row = []
            for channel in range(32):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        word = int(source_words[image, channel, y + dy, x + dx]) if (
                            0 <= y + dy < 32 and 0 <= x + dx < 32) else 0
                        require(oracle.bf16(word) == word, "source is not numeric BF16")
                        row.append(word)
            left.append(row + [0] * 96)
    selected = (temporary / "decoder-conv-in.f32").read_bytes()
    require(len(selected) == 1179648, "pinned weight slice size changed")
    original = np.frombuffer(selected, dtype="<u4").reshape(1024, 288)
    right = [[oracle.bf16(int(word)) for word in row] + [0] * 96 for row in original]
    return left, right, sha256(selected).hexdigest()


def check_truth(actual, reference, candidate, bits):
    for prefix, rows in (("reference", reference), ("candidate", candidate)):
        for index, row in enumerate(rows):
            converted = [oracle.bf16(int(word)) for word in row]
            codes, exponent, reconstruction = oracle.encode(converted, bits)
            maximum = max(word & 0x7FFFFFFF for word in converted)
            state, mode = oracle.observer(maximum)
            for name, expected in (("values", converted), ("reconstructed", reconstruction)):
                require(words(actual[prefix + "_" + name])[index].tolist() == expected,
                        "truth tensor changed")
            require(actual[prefix + "_codes"][index].tolist() == codes
                    and int(actual[prefix + "_exponents"][index]) == exponent,
                    "truth codes/header changed")
            require((int(words(actual[prefix + "_maximum"])[index]),
                     int(words(actual[prefix + "_state"])[index]), int(actual[prefix + "_mode"][index]))
                    == (maximum, state, mode), "truth observer changed")


def audit(directory, temporary):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete" and report["schema"] == 1, "incomplete evidence")
    require(report["positions"] == [list(value) for value in POSITIONS]
            and report["real_K_parts"] == [128, 128, 32]
            and report["rows"] == 16 and report["physical_K"] == 384
            and report["columns"] == 1024 and report["N_panel"] == 128,
            "fixed pilot geometry changed")
    require(report["source_input"] == dict(path=INPUT, sha256=INPUT_SHA, after_scaling=True,
                                           rescaling_applied=False), "source semantics changed")
    require(report["controller"] == dict(prior_state=1.0, previous_mode=0, lower=0.5, upper=2.0,
                                         update="Q16(RN32(RN32(s/2)+RN32(A/2)))"),
            "isolated controller fixture changed")
    for name, expected in report["provenance"]["source_sha256"].items():
        require(Path(name).name == name and sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                == expected, "executed source changed")
    left, right, slice_hash = source_operands(temporary)
    weight = report["weight_source"]
    require(weight["selected_sha256"] == slice_hash and weight["selected_bytes"] == 1179648
            and weight["repository"] == "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
            and weight["filename"] == "vae/diffusion_pytorch_model.safetensors"
            and weight["revision"] == "aa76e7f4f4928f378716b6716a2130fba3caf5b1"
            and weight["tensor"] == "decoder.conv_in.weight"
            and weight["full_file_sha_from_lfs_metadata"] == "dfd991d1b54ffabf22745c5885589d8f2a7bc59930d95d92bd741c4fc64454bb"
            and weight["full_file_bytes"] == 1249044836
            and not weight["full_file_bytes_verified"], "weight provenance changed")
    base = load(directory, report["base"])
    require(words(base["left"]).tolist() == left, "window construction changed")
    reference, candidate = words(base["reference"]), words(base["candidate"])
    require(reference.shape == candidate.shape == (16, 1024), "output shape changed")
    beta = [[max(right[j][k] & 0x7FFFFFFF for j in range(p * 128, (p + 1) * 128))
             for k in range(384)] for p in range(8)]
    require(words(base["beta"]).tolist() == beta, "prepared beta changed")
    coefficient = oracle.upper_add(gamma(131), gamma(39))
    require(int(words(base["coefficient"])) == coefficient, "rounding-depth coefficient changed")
    right_norm = [oracle.upper_root(oracle.upper_tree(oracle.upper_product(word, word) for word in row))
                  for row in right]
    left_norm = [oracle.upper_root(oracle.upper_tree(oracle.upper_product(word, word) for word in row))
                 for row in left]
    require(words(base["right_norm"]).tolist() == right_norm
            and words(base["left_norm"]).tolist() == left_norm, "norm preparation changed")
    allowances = {name: words(base[name]) for name in BOUND_NAMES}
    zero_products = 0
    for image_row, lhs in enumerate(left):
        weighted = [oracle.upper_product(coefficient, oracle.upper_tree(
            oracle.upper_product(a & 0x7FFFFFFF, b) for a, b in zip(lhs, panel, strict=True)))
            for panel in beta]
        for column, rhs in enumerate(right):
            h, c, products = oracle.native_dot(lhs, rhs)
            zero_products += sum((word & 0x7FFFFFFF) == 0 for word in products)
            require((int(reference[image_row, column]), int(candidate[image_row, column])) == (h, c),
                    "native reduction graph changed")
            l2 = oracle.upper_product(coefficient, oracle.upper_product(left_norm[image_row], right_norm[column]))
            diagnostic = oracle.upper_product(coefficient, oracle.upper_tree(word & 0x7FFFFFFF for word in products))
            expected = dict(weighted=weighted[column // 128], cauchy=l2,
                            combined=min(weighted[column // 128], l2), diagnostic=diagnostic)
            difference = abs(oracle.units(h) - oracle.units(c))
            for name, value in expected.items():
                require(int(allowances[name][image_row, column]) == value, "native source allowance changed")
                require(oracle.units(value) >= difference, "realized reference discrepancy exceeds allowance")
        print(json.dumps(dict(audited_row=image_row, columns=1024)), flush=True)
    require(report["arithmetic"] == dict(products_each=16 * 384 * 1024,
            product_zero_each=zero_products, reference_additions=16 * 1024 * 387,
            candidate_additions=16 * 1024 * 399, reference_depth=131, candidate_depth=39,
            fused=False), "native graph counts changed")
    work = dict(weight_max_comparisons=384 * 8 * 127,
        weight_norm_squares=384 * 1024, weight_norm_tree_additions=511 * 1024,
        weight_norm_roots=1024, prepared_beta_values=384 * 8,
        prepared_column_norm_values=1024, prepared_payload_bytes=(384 * 8 + 1024 + 1) * 4,
        weighted_live_products=16 * 384 * 8, weighted_live_tree_additions=16 * 511 * 8,
        live_row_norm_squares=16 * 384, live_row_norm_tree_additions=16 * 511,
        live_row_norm_roots=16, cauchy_live_norm_products=16 * 1024,
        weighted_coefficient_products=16 * 8, cauchy_coefficient_products=16 * 1024,
        diagnostic_coefficient_products=16 * 1024, combined_minimum_queries=16 * 1024,
        diagnostic_absolute_products=16 * 384 * 1024,
        diagnostic_tree_additions=16 * 511 * 1024)
    require(set(report["summary_work"]) == set(work) | {"notes"}
            and all(report["summary_work"][key] == value for key, value in work.items()),
            "prepared/live scalar accounting changed")
    truth_axes = {(row["bits"], row["panel"]) for row in report["truths"]}
    gate_axes = {(row["bound"], row["bits"], row["panel"]) for row in report["gates"]}
    require(len(report["truths"]) == 16 and truth_axes == {(b, n) for b in (4, 8) for n in range(8)},
            "omitted or duplicated truth")
    require(len(report["gates"]) == 64 and gate_axes == {
        (name, b, n) for name in BOUND_NAMES for b in (4, 8) for n in range(8)}, "omitted or duplicated gate")
    truths = {}
    for record in report["truths"]:
        panel, bits = record["panel"], record["bits"]
        selected = slice(panel * 128, (panel + 1) * 128)
        actual = load(directory, record)
        check_truth(actual, reference[:, selected], candidate[:, selected], bits)
        truths[bits, panel] = actual
        for name, key in (("code", "codes"), ("header", "exponents"), ("state", "state"), ("mode", "mode")):
            mismatch = int((actual["reference_" + key] != actual["candidate_" + key]).sum())
            require(record["actual_" + name + "_mismatches"] == mismatch, "truth mismatch count changed")
    for record in report["gates"]:
        name, bits, panel = record["bound"], record["bits"], record["panel"]
        selected = slice(panel * 128, (panel + 1) * 128)
        arrays = load(directory, record)
        counts = check_gate(candidate[:, selected], allowances[name][:, selected], arrays, bits)
        require(counts == record["counts"], "gate count changed")
        require(record["joint_without_raw"] == int((arrays["joint"] & ~arrays["raw_box"]).sum())
                and record["update_without_exact_max"] == int((arrays["complete_update"] & ~arrays["exact_max"]).sum()),
                "effect contrast count changed")
        truth = truths[bits, panel]
        for row in range(16):
            if arrays["data"][row]:
                require(np.array_equal(truth["reference_codes"][row], truth["candidate_codes"][row])
                        and truth["reference_exponents"][row] == truth["candidate_exponents"][row],
                        "false data certificate")
            if arrays["complete_update"][row]:
                require(truth["reference_state"][row] == truth["candidate_state"][row]
                        and truth["reference_mode"][row] == truth["candidate_mode"][row],
                        "false complete controller certificate")
    require(len(report["summary"]) == 8 and {(row["bound"], row["bits"]) for row in report["summary"]}
            == {(name, bits) for name in BOUND_NAMES for bits in (4, 8)}, "summary groups omitted")
    for row in report["summary"]:
        selected = [record for record in report["gates"] if
                    record["bound"] == row["bound"] and record["bits"] == row["bits"]]
        require(row["panels"] == 128 and all(row[name] == sum(item["counts"][name] for item in selected)
                                            for name in FLAGS), "summary changed")
        for name in ("joint_without_raw", "update_without_exact_max"):
            require(row[name] == sum(item[name] for item in selected), "summary contrast changed")
    result = dict(status="passed", outputs=16 * 1024, native_dot_products=16 * 384 * 1024,
                  gate_panels=4 * 2 * 128, truths=16, gates=64,
                  arithmetic="independent integer dyadics", producer_imported=False)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--temporary", type=Path, required=True)
    arguments = parser.parse_args()
    audit(arguments.directory, arguments.temporary)


if __name__ == "__main__":
    main()
