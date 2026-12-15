"""Frozen native front-end source family and exact whole-receiver evaluation."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile

from whole_receiver_bounds import encode, fixed, multiply, power_two
from whole_receiver_data import load


FORMAT = "balanced-fp8-residuals-v1"
PARENT = Path("reports/statistics/2026-12-15-whole-receiver-scope/evidence.zip")
PARENT_SHA = "9bd71e74bcae4b8859027f47714e49eb0ffa7715fdb6769c8108337e0a902671"


def fp8_value(word: int) -> Fraction | None:
    field, fraction = (word >> 3) & 15, word & 7
    if field == 15 and fraction == 7:
        return None
    value = (Fraction(fraction, 512) if field == 0 else
             (8 + fraction) * power_two(field - 10))
    return -value if word & 128 else value


def source(signs: list[int]) -> dict:
    units = [192 - value for value in signs] + [0] * 64
    values = [Fraction(value, 128) for value in units]
    maximum = max(values)
    exponent = next(e for e in range(-149, 128) if 448 * power_two(e) >= maximum)
    step = power_two(exponent)
    book = [(word, fp8_value(word)) for word in range(256)
            if fp8_value(word) is not None]
    converted = {}
    for value in set(values):
        word, decoded = min(book, key=lambda item: (
            abs(step * item[1] - value), item[0] & 1, item[0]))
        converted[value] = (word, decoded * step)
    codes = [converted[x][0] for x in values]
    reconstructed = [converted[x][1] for x in values]
    residual = [q - x for q, x in zip(reconstructed, values, strict=True)]
    words = [struct.unpack("<I", struct.pack("<f", float(x)))[0] >> 16 for x in values]
    return {
        "pattern": signs, "scale_exponent": exponent, "bf16_words": words,
        "fp8_codes": codes, "source_units_1_over_128": units,
        "reconstructed_units_1_over_128": [int(x * 128) for x in reconstructed],
        "residual_units_1_over_128": [int(x * 128) for x in residual],
        "statistics": {
            "histogram_bf16": {str(word): words.count(word) for word in sorted(set(words))},
            "source_max": encode(maximum), "source_min_active": encode(min(values[:192])),
            "source_sum": encode(sum(values)),
            "source_energy": encode(sum(x * x for x in values)),
            "residual_sum": encode(sum(residual)),
            "source_sse": encode(sum(x * x for x in residual)),
            "residual_square_units_1_over_16384": [int(x * x * 16384) for x in residual],
        },
    }


def evaluate(root: Path):
    matrix, manifest = load(root)
    parent_blob = (root / PARENT).read_bytes()
    if sha256(parent_blob).hexdigest() != PARENT_SHA:
        raise ValueError("frozen parent archive")
    with zipfile.ZipFile(root / PARENT) as z:
        frames = json.loads(z.read("frame.json"))
        parent_report = json.loads(z.read("report.json"))
        if json.loads(z.read("audit.json"))["status"] != "PASS":
            raise ValueError("parent independent audit")
    if parent_report["reconstructed_sha256"] != manifest["metadata"]["reconstructed_identity"]["sha256"]:
        raise ValueError("parent receiver identity")
    frame = [[struct.unpack(">d", bytes.fromhex(word))[0] for word in row]
             for row in frames["saved-expansion"]["words"]]
    w, we = fixed(matrix)
    q, _ = fixed(frame)
    wq = multiply(w, q)
    directions = []
    for column in range(192):
        numerator = sum(row[column]**2 for row in wq)
        denominator = sum(row[column]**2 for row in q)
        directions.append(Fraction(numerator, denominator) * power_two(2 * we))
    chosen = [min(range(192), key=lambda i: (directions[i], i)),
              min(range(192), key=lambda i: (-directions[i], i))]
    rows = []
    coarse = [192 * sum(row) for row in w]
    losses, outputs = [], []
    diagonal_error = Fraction(sum(x * x for row in w for x in row)) * power_two(2 * we - 14)
    parent_frame = parent_report["cases"][0]["frame"]
    for name, column in zip(("low-direction", "high-direction"), chosen, strict=True):
        order = sorted(range(192), key=lambda i: (q[i][column], i))
        signs = [1] * 192
        for i in order[:96]:
            signs[i] = -1
        record = source(signs)
        fine = [sum(a * b for a, b in zip(row, record["source_units_1_over_128"][:192], strict=True))
                for row in w]
        error = [a - b for a, b in zip(coarse, fine, strict=True)]
        loss = Fraction(sum(x * x for x in error)) * power_two(2 * we - 14)
        sse = Fraction(*map(int, record["statistics"]["source_sse"]))
        record.update({"name": name, "direction_column": column,
                       "receiving_sse": encode(loss),
                       "receiver_diagonal_residual_energy": encode(diagonal_error),
                       "global_scalar_interval": [encode(Fraction(*map(int, parent_frame[k])) * sse)
                                                  for k in ("lambda_lower", "lambda_upper")]})
        rows.append(record)
        losses.append(loss)
        outputs.append({"name": name, "fine_units": fine, "error_units": error})
    contrast = losses[0] != losses[1]
    beta = sum(losses) / 2 if contrast else None
    report = {
        "format": FORMAT, "status": "COMPLETE", "n": 768, "k": 192,
        "physical_k": 256, "sources": rows,
        "all_192_rayleigh_quotients": [encode(x) for x in directions],
        "selected_columns": chosen,
        "reconstructed_sha256": manifest["metadata"]["reconstructed_identity"]["sha256"],
        "unequal_receiving_losses": contrast,
        "same_listed_statistics": rows[0]["statistics"] == rows[1]["statistics"],
        "same_quantized_codes": rows[0]["fp8_codes"] == rows[1]["fp8_codes"],
        "budget_witness": encode(beta) if beta is not None else None,
        "fp8_feasible_at_witness": [loss <= beta for loss in losses] if beta is not None else None,
        "proposal_receiver_product_terms": 768 * 192 * 192,
        "scope": "valid BF16/current-range E4M3FN front-end inputs; exact-real saved W8 receiver, not neural reachability or native receiving arithmetic",
    }
    return report, {"common_exponent": we - 7, "coarse_units": coarse, "sources": outputs}
