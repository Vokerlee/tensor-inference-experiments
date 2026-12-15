"""Independent midpoint/native-word and full receiving-output audit."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import zipfile

from audit_balanced_fp8 import finite_book
from audit_whole_receiver_scope import decode_words, inputs, outer, packed, pair, scale


ROOT = Path(__file__).resolve().parents[1]
PARENT = "reports/statistics/2026-12-15-whole-receiver-scope/evidence.zip"
PARENT_SHA = "9bd71e74bcae4b8859027f47714e49eb0ffa7715fdb6769c8108337e0a902671"


def value(word, bits=32):
    assert isinstance(word, int) and 0 <= word < 1 << bits
    m, e = pair(word << 16 if bits == 16 else word, 32)
    return Fraction(m) * scale(e)


def midpoint_check(word, target, bits=32, *, square_root=False):
    """Prove this word's RNE cell contains the exact arithmetic target."""
    target = Fraction(target)
    if not target:
        assert word == 0
        return
    sign = int(target < 0)
    assert (word >> (bits - 1)) == sign
    magnitude = word & ((1 << (bits - 1)) - 1)
    assert magnitude > 1
    lower = (value(magnitude - 1, bits) + value(magnitude, bits)) / 2
    upper = (value(magnitude, bits) + value(magnitude + 1, bits)) / 2
    if square_root:
        assert sign == 0 and lower > 0
        lower, upper = lower * lower, upper * upper
    target = abs(target)
    assert lower <= target <= upper
    assert target not in (lower, upper) or magnitude & 1 == 0


def reference_round(target, bits=32, *, square_root=False):
    """Use a float guess only to find candidates; exact cells certify them."""
    target = Fraction(target)
    if not target:
        return 0
    guess = math.sqrt(float(target)) if square_root else abs(float(target))
    guess_word = int.from_bytes(struct.pack(">f", guess), "big")
    if bits == 16:
        guess_word >>= 16
    sign = int(target < 0) << (bits - 1)
    accepted = []
    for candidate in (guess_word - 1, guess_word, guess_word + 1):
        word = candidate | sign
        try:
            midpoint_check(word, target, bits, square_root=square_root)
        except (AssertionError, ValueError):
            continue
        accepted.append(word)
    assert len(accepted) == 1, "no unique independently certified rounding"
    return accepted[0]


def normalization(words):
    inputs32 = [word << 16 for word in words]

    def scan(sequence):
        result, total = [], 0
        for word in sequence:
            total = reference_round(value(total) + value(word))
            result.append(total)
        return result

    prefix = scan(inputs32)
    mean = reference_round(value(prefix[-1]) / 192)
    centered = [reference_round(value(word) - value(mean)) for word in inputs32]
    squares = [reference_round(value(word) * value(word)) for word in centered]
    square_prefix = scan(squares)
    variance = reference_round(value(square_prefix[-1]) / 192)
    epsilon = reference_round(Fraction(1, 65536))
    denominator = reference_round(value(variance) + value(epsilon))
    root = reference_round(value(denominator), square_root=True)
    quotients = [reference_round(value(word) / value(root)) for word in centered]
    stored = [reference_round(value(word), 16) for word in quotients]
    assert value(mean) == 0 and value(variance) == Fraction(16385, 16384)
    assert stored == words
    return {
        "input_bf16_words": words, "source_prefix_f32_words": prefix,
        "mean_f32_word": mean, "centered_f32_words": centered,
        "square_f32_words": squares, "square_prefix_f32_words": square_prefix,
        "variance_f32_word": variance, "epsilon_f32_word": epsilon,
        "denominator_f32_word": denominator, "sqrt_f32_word": root,
        "quotient_f32_words": quotients, "stored_bf16_words": stored,
        "fixes_source_words": True,
    }


def metadata_check(directory, protocol):
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["format"] == "normalized-fp8-v1"
    assert metadata["protocol_sha256"] == protocol
    assert metadata["source_commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    names = {"scripts/" + name + ".py" for name in (
        "normalized_fp8_sources", "probe_normalized_fp8", "audit_normalized_fp8",
        "check_normalized_fp8", "balanced_fp8_residuals", "audit_balanced_fp8",
        "whole_receiver_data", "whole_receiver_bounds", "audit_whole_receiver_scope",
        "research_log_capsule")}
    names.add(".github/workflows/normalized-fp8.yml")
    assert set(metadata["source_sha256"]) == names
    for name in names:
        assert sha256((ROOT / name).read_bytes()).hexdigest() == metadata["source_sha256"][name]
    input_names = {PARENT, *["data/whole-receiver-scope-20261215/" + name
                             for name in ("README.md", "manifest.json", "weights.zip")]}
    assert set(metadata["input_sha256"]) == input_names
    for name in input_names:
        assert sha256((ROOT / name).read_bytes()).hexdigest() == metadata["input_sha256"][name]
    assert metadata["parent_sha256"] == PARENT_SHA


def derive(directory, protocol):
    metadata_check(directory, protocol)
    assert sha256((ROOT / PARENT).read_bytes()).hexdigest() == PARENT_SHA
    with zipfile.ZipFile(ROOT / PARENT) as archive:
        parent = json.loads(archive.read("report.json"))
        frame_words = json.loads(archive.read("frame.json"))["saved-expansion"]["words"]
        assert json.loads(archive.read("audit.json"))["status"] == "PASS"
    (w, we), manifest = inputs()
    assert parent["reconstructed_sha256"] == manifest["metadata"]["reconstructed_identity"]["sha256"]
    frame, _ = decode_words(frame_words, 192, 192)
    gram = outer(w)
    sources, output_rows, losses = [], [], []
    base = [1] * 96 + [-1] * 96
    all_coarse = None
    book = finite_book()
    assert len(book) == 254
    bounds = parent["cases"][0]["frame"]
    for column in (5, 3):
        negative = set()
        for start in (0, 96):
            order = sorted(range(start, start + 96), key=lambda i: (frame[i][column], i))
            negative.update(order[:48])
        signs = [-1 if i in negative else 1 for i in range(192)]
        units = [128 * b - v for b, v in zip(base, signs, strict=True)] + [0] * 64
        words = [reference_round(Fraction(u, 128), 16) for u in units]
        trace = normalization(words[:192])
        values = [value(word, 16) for word in words]
        assert sum(values) == 0 and sum(x * x for x in values) == 192 * Fraction(16385, 16384)
        maximum = max(map(abs, values))
        exponent = min(e for e in range(-149, 128) if 448 * scale(e) >= maximum)
        assert exponent == -8
        codes, decoded = [], []
        for x in values:
            _, _, word, level = min((abs(level * scale(exponent) - x), word & 1, word, level)
                                     for word, level in book)
            codes.append(word)
            decoded.append(level * scale(exponent))
        assert codes == [0x78] * 96 + [0xF8] * 96 + [0] * 64
        assert decoded == [Fraction(x) for x in base] + [Fraction(0)] * 64
        residual = [a - b for a, b in zip(decoded, values, strict=True)]
        eu = [int(x * 128) for x in residual]
        assert eu == signs + [0] * 64 and sum(residual[:96]) == sum(residual[96:]) == 0
        fine = [sum(row[i] * units[i] for i in range(192)) for row in w]
        coarse = [sum(row[i] * base[i] * 128 for i in range(192)) for row in w]
        error = [a - b for a, b in zip(coarse, fine, strict=True)]
        loss = Fraction(sum(signs[i] * gram[i][j] * signs[j]
                            for i in range(192) for j in range(192))) * scale(2 * we - 14)
        assert loss == sum(x * x for x in error) * scale(2 * we - 14)
        sse = sum(x * x for x in residual)
        diagonal = sum(gram[i][i] for i in range(192)) * scale(2 * we - 14)
        intervals = [Fraction(*map(int, bounds[key])) * sse
                     for key in ("lambda_lower", "lambda_upper")]
        assert intervals[0] <= loss <= intervals[1]
        statistics = {
            "histogram_bf16": {str(word): words.count(word) for word in sorted(set(words))},
            "source_max_abs": packed(maximum), "source_sum": packed(sum(values)),
            "source_energy": packed(sum(x * x for x in values)),
            "residual_sum": packed(sum(residual)),
            "residual_half_sums": [packed(sum(residual[:96])), packed(sum(residual[96:192]))],
            "source_sse": packed(sse),
            "residual_square_units_1_over_16384": [x * x for x in eu],
        }
        name = f"column-{column}"
        sources.append({
            "name": name, "direction_column": column, "signs": signs, "base_signs": base,
            "source_units_1_over_128": units, "bf16_words": words,
            "fp8_codes": codes, "scale_exponent": exponent, "producer": trace,
            "statistics": statistics,
            "reconstructed_units_1_over_128": [128 * x for x in base] + [0] * 64,
            "residual_units_1_over_128": eu, "receiving_sse": packed(loss),
            "receiver_diagonal_residual_energy": packed(diagonal),
            "global_scalar_interval": [packed(x) for x in intervals],
        })
        output_rows.append({"name": name, "fine_units": fine, "error_units": error})
        losses.append(loss)
        if all_coarse is None:
            all_coarse = coarse
        assert all_coarse == coarse
    contrast = losses[0] != losses[1]
    beta = sum(losses) / 2 if contrast else None
    report = {
        "format": "normalized-fp8-v1", "status": "COMPLETE", "n": 768, "k": 192,
        "physical_k": 256, "selected_columns": [5, 3], "sources": sources,
        "reconstructed_sha256": manifest["metadata"]["reconstructed_identity"]["sha256"],
        "producer_fixes_sources": True,
        "same_listed_statistics": sources[0]["statistics"] == sources[1]["statistics"],
        "same_quantized_codes": sources[0]["fp8_codes"] == sources[1]["fp8_codes"],
        "unequal_receiving_losses": contrast, "budget_witness": packed(beta) if beta is not None else None,
        "fp8_feasible_at_witness": [loss <= beta for loss in losses] if beta is not None else None,
        "scope": ("declared FP32 LayerNorm and BF16-store producer; exact-real saved W8 receiver; "
                  "not trained-layer reachability, native receiving arithmetic or task quality"),
    }
    return report, {"common_exponent": we - 7, "coarse_units": all_coarse, "sources": output_rows}


def verify(report, outputs, expected):
    if report != expected[0] or outputs != expected[1]:
        raise ValueError("independent producer/word/receiving record mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    expected = derive(args.directory, args.protocol_sha256)
    verify(json.loads((args.directory / "report.json").read_text()),
           json.loads((args.directory / "outputs.json").read_text()), expected)
    result = {"status": "PASS", "sources": 2, "normalization_values_per_source": 192,
              "physical_words_per_source": 256, "receiver_outputs_per_source": 768,
              "candidate_imports": False, "rounding": "independent exact midpoint cells",
              "protocol_sha256": args.protocol_sha256}
    (args.directory / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
