"""Independent native-word and exact-Gram audit of the frozen balanced pair."""

from fractions import Fraction
from hashlib import sha256
import argparse
import json
from pathlib import Path
import subprocess
import zipfile

from audit_whole_receiver_scope import decode_words, inputs, outer, packed, pair, scale


ROOT = Path(__file__).resolve().parents[1]
PARENT = "reports/statistics/2026-12-15-whole-receiver-scope/evidence.zip"
PARENT_SHA = "9bd71e74bcae4b8859027f47714e49eb0ffa7715fdb6769c8108337e0a902671"


def finite_book():
    positive = [(fraction, Fraction(fraction, 512)) for fraction in range(8)]
    for exponent in range(1, 16):
        for fraction in range(8):
            if exponent == 15 and fraction == 7:
                continue
            positive.append(((exponent << 3) | fraction,
                             Fraction(8 + fraction) * scale(exponent - 10)))
    return positive + [(word | 128, -value) for word, value in positive]


def derive(directory, protocol):
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["format"] == "balanced-fp8-residuals-v1"
    assert metadata["protocol_sha256"] == protocol
    assert metadata["source_commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    names = {"scripts/" + name + ".py" for name in (
        "balanced_fp8_residuals", "probe_balanced_fp8", "audit_balanced_fp8",
        "check_balanced_fp8", "whole_receiver_data", "whole_receiver_bounds",
        "audit_whole_receiver_scope", "research_log_capsule")}
    names.add(".github/workflows/balanced-fp8.yml")
    assert set(metadata["source_sha256"]) == names
    for name in names:
        assert sha256((ROOT / name).read_bytes()).hexdigest() == metadata["source_sha256"][name]
    input_names = {PARENT, *["data/whole-receiver-scope-20261215/" + name
                             for name in ("README.md", "manifest.json", "weights.zip")]}
    assert set(metadata["input_sha256"]) == input_names
    for name in input_names:
        assert sha256((ROOT / name).read_bytes()).hexdigest() == metadata["input_sha256"][name]
    assert metadata["parent_sha256"] == PARENT_SHA
    assert sha256((ROOT / PARENT).read_bytes()).hexdigest() == PARENT_SHA
    with zipfile.ZipFile(ROOT / PARENT) as z:
        parent = json.loads(z.read("report.json"))
        words = json.loads(z.read("frame.json"))["saved-expansion"]["words"]
        assert json.loads(z.read("audit.json"))["status"] == "PASS"
    (w, we), manifest = inputs()
    assert parent["reconstructed_sha256"] == manifest["metadata"]["reconstructed_identity"]["sha256"]
    q, _ = decode_words(words, 192, 192)
    g = outer(w)
    quotients = []
    for column in range(192):
        v = [row[column] for row in q]
        numerator = sum(v[i] * sum(g[i][j] * v[j] for j in range(192)) for i in range(192))
        quotients.append(Fraction(numerator, sum(x * x for x in v)) * scale(2 * we))
    low = sorted(range(192), key=lambda i: (quotients[i], i))[0]
    high = sorted(range(192), key=lambda i: (-quotients[i], i))[0]
    book = finite_book()
    assert len(book) == 254 and set(word for word, _ in book) == set(range(256)) - {127, 255}
    source_records, output_records, losses = [], [], []
    all_coarse = None
    parent_frame = parent["cases"][0]["frame"]
    for name, column in (("low-direction", low), ("high-direction", high)):
        order = sorted(range(192), key=lambda i: (q[i][column], i))
        negative = set(order[:96])
        signs = [-1 if i in negative else 1 for i in range(192)]
        assert sum(signs) == 0
        units = [192 - s for s in signs] + [0] * 64
        bf16 = [0x3f80 + value - 128 if value else 0 for value in units]
        values = [Fraction(m) * scale(e) for m, e in (pair(word << 16, 32) for word in bf16)]
        assert values == [Fraction(x, 128) for x in units]
        maximum = max(values)
        exponent = min(e for e in range(-149, 128) if 448 * scale(e) >= maximum)
        assert exponent == -8 and 448 * scale(exponent - 1) < maximum
        encoded, decoded = [], []
        for value in values:
            distances = [(abs(level * scale(exponent) - value), word & 1, word, level)
                         for word, level in book]
            _, _, word, level = min(distances)
            encoded.append(word)
            decoded.append(level * scale(exponent))
        assert encoded == [124] * 192 + [0] * 64
        assert decoded == [Fraction(3, 2)] * 192 + [Fraction(0)] * 64
        residual = [a - b for a, b in zip(decoded, values, strict=True)]
        eu = [int(x * 128) for x in residual]
        assert eu == signs + [0] * 64
        fine = [sum(row[i] * units[i] for i in range(192)) for row in w]
        coarse = [sum(row[i] * int(decoded[i] * 128) for i in range(192)) for row in w]
        error = [a - b for a, b in zip(coarse, fine, strict=True)]
        loss = Fraction(sum(signs[i] * g[i][j] * signs[j]
                            for i in range(192) for j in range(192))) * scale(2 * we - 14)
        assert loss == Fraction(sum(x * x for x in error)) * scale(2 * we - 14)
        sse = sum(x * x for x in residual)
        bounds = [Fraction(*map(int, parent_frame[k])) * sse
                  for k in ("lambda_lower", "lambda_upper")]
        assert bounds[0] <= loss <= bounds[1]
        diagonal = sum(g[i][i] * eu[i]**2 for i in range(192)) * scale(2 * we - 14)
        stats = {
            "histogram_bf16": {str(word): bf16.count(word) for word in sorted(set(bf16))},
            "source_max": packed(maximum), "source_min_active": packed(min(values[:192])),
            "source_sum": packed(sum(values)), "source_energy": packed(sum(x * x for x in values)),
            "residual_sum": packed(sum(residual)), "source_sse": packed(sse),
            "residual_square_units_1_over_16384": [x * x for x in eu],
        }
        source_records.append({
            "pattern": signs, "scale_exponent": exponent, "bf16_words": bf16,
            "fp8_codes": encoded, "source_units_1_over_128": units,
            "reconstructed_units_1_over_128": [int(x * 128) for x in decoded],
            "residual_units_1_over_128": eu, "statistics": stats,
            "name": name, "direction_column": column, "receiving_sse": packed(loss),
            "receiver_diagonal_residual_energy": packed(diagonal),
            "global_scalar_interval": [packed(x) for x in bounds]})
        output_records.append({"name": name, "fine_units": fine, "error_units": error})
        losses.append(loss)
        if all_coarse is None:
            all_coarse = coarse
        assert coarse == all_coarse
    contrast = losses[0] != losses[1]
    beta = sum(losses) / 2 if contrast else None
    expected = {
        "format": "balanced-fp8-residuals-v1", "status": "COMPLETE", "n": 768, "k": 192,
        "physical_k": 256, "sources": source_records,
        "all_192_rayleigh_quotients": [packed(x) for x in quotients],
        "selected_columns": [low, high],
        "reconstructed_sha256": manifest["metadata"]["reconstructed_identity"]["sha256"],
        "unequal_receiving_losses": contrast,
        "same_listed_statistics": source_records[0]["statistics"] == source_records[1]["statistics"],
        "same_quantized_codes": source_records[0]["fp8_codes"] == source_records[1]["fp8_codes"],
        "budget_witness": packed(beta) if beta is not None else None,
        "fp8_feasible_at_witness": [loss <= beta for loss in losses] if beta is not None else None,
        "proposal_receiver_product_terms": 768 * 192 * 192,
        "scope": "valid BF16/current-range E4M3FN front-end inputs; exact-real saved W8 receiver, not neural reachability or native receiving arithmetic"}
    outputs = {"common_exponent": we - 7, "coarse_units": all_coarse, "sources": output_records}
    return expected, outputs


def verify(report, outputs, expected):
    if report != expected[0] or outputs != expected[1]:
        raise ValueError("independent native-word/receiver record mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    expected = derive(args.directory, args.protocol_sha256)
    verify(json.loads((args.directory / "report.json").read_text()),
           json.loads((args.directory / "outputs.json").read_text()), expected)
    result = {"status": "PASS", "sources": 2, "physical_words_per_source": 256,
              "receiver_outputs_per_source": 768, "rayleigh_columns": 192,
              "candidate_imports": False, "protocol_sha256": args.protocol_sha256}
    (args.directory / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
