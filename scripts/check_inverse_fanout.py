"""Enumerate row sets with minimum inverse work and peak fan-out at most four."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from inverse_fanout import (
    determinant, inverse_columns, inverse_scaled, matvec, presentations, tensor_rows, word_classes,
)


def score(divisor, decoder):
    # Prefer unit denominator, then odd, then small divisor and short rows.
    lengths = [sum(bool(x) for x in row) for row in decoder]
    return (int(divisor % 2 == 0), divisor, max(lengths), sum(lengths),
            max(abs(x) for row in decoder for x in row))


def run():
    classes = list(word_classes())
    histogram = Counter()
    best = None
    selected = None
    for family in classes:
        for words in presentations(family):
            encoder = tensor_rows(words)
            det = determinant(encoder)
            histogram[det] += 1
            if det == 0 or (best and best[0] == 0 and det % 2 == 0):
                continue
            divisor, decoder = inverse_scaled(encoder)
            current = score(divisor, decoder)
            if best is None or current < best:
                best = current
                selected = (words, encoder, decoder, divisor, det)
    words, encoder, decoder, divisor, det = selected
    assert best[0] == 0
    for i, col in enumerate(zip(*encoder)):
        assert matvec(decoder, col) == [divisor * (i == j) for j in range(8)]
    columns = [matvec(encoder, col) for col in inverse_columns()]
    loads = [sum(bool(x) for x in col) for col in columns]
    assert sum(loads) == 216 and max(loads) == 4
    assert set(abs(x) for col in columns for x in col) <= {0, 1, 2, 4, 8}
    assert [sum(bool(x) for x in row) for row in zip(*columns)] == [27] * 8
    for col, target in zip(columns, inverse_columns(), strict=True):
        assert matvec(decoder, col) == [x * divisor for x in target]
    return dict(classes=classes, determinants=dict(sorted(histogram.items())),
                choice=words, determinant=det, divisor=divisor, score=best,
                encoder=encoder, decoder=decoder, load=dict(sorted(Counter(loads).items())),
                signed_routes=columns)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    result = run()
    print(len(result["classes"]), result["determinants"], result["score"], result["load"])
    path.write_text(json.dumps(result, indent=2) + "\n")
