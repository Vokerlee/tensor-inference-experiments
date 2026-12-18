"""Fixed payload allocation, exact row arithmetic and a sign ablation."""

from itertools import combinations, permutations
import json
from pathlib import Path
import sys

from contrast_operand_lowering import quantize
from learned_column_observer_inputs import PROTOCOL, captured


K = 256
PAIRS = tuple(combinations(range(3), 2))
MODES = ((6, 6, 6), *permutations((5, 6, 7)), *permutations((4, 6, 8)))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def squared(x):
    return dot(x, x)


def blocks(row):
    assert len(row) == 3 * K
    return tuple(row[i:i + K] for i in range(0, len(row), K))


def prepare(weights):
    # Compile a sparse signed correction, with stable index-order ties.
    columns = blocks(tuple(zip(*weights, strict=True)))
    diagonal = [[squared(c) for c in group] for group in columns]
    sparse = {}
    for i, j in PAIRS:
        entries = [(dot(a, b), u, v) for u, a in enumerate(columns[i])
                   for v, b in enumerate(columns[j])]
        sparse[i, j] = sorted(entries, key=lambda e: -abs(e[0]))[:16]
    kernels = list(zip(*(blocks(w) for w in weights), strict=True))
    return diagonal, sparse, kernels


def evaluate(row, weights, tables):
    diagonal, sparse, kernels = tables
    residual, source, approx, product = {}, {}, {}, {}
    for i, part in enumerate(blocks(row)):
        for bits in range(4, 9):
            key = i, bits
            delta = [a - b for a, b in zip(quantize(part, bits), part, strict=True)]
            residual[key] = delta
            source[key] = squared(delta)
            approx[key] = dot(diagonal[i], [v * v for v in delta])
            # Diagnostic only. Neither feasible score uses this product.
            product[key] = [dot(w, delta) for w in kernels[i]]

    metrics = {k: [] for k in ('source', 'diagonal', 'unsigned', 'signed',
                                'block_oracle', 'oracle')}
    for mode in MODES:
        keys = list(enumerate(mode))
        metrics['source'].append(sum(source[k] for k in keys))
        base = sum(approx[k] for k in keys)
        metrics['diagonal'].append(base)
        terms = [2 * c * residual[keys[i]][u] * residual[keys[j]][v]
                 for i, j in PAIRS for c, u, v in sparse[i, j]]
        metrics['signed'].append(base + sum(terms))
        metrics['unsigned'].append(base + sum(map(abs, terms)))
        vectors = [product[k] for k in keys]
        local = sum(map(squared, vectors))
        total = squared([sum(z) for z in zip(*vectors, strict=True)])
        assert total == local + 2 * sum(dot(vectors[i], vectors[j]) for i, j in PAIRS)
        metrics['block_oracle'].append(local)
        metrics['oracle'].append(total)
    winner = min(range(len(MODES)), key=metrics['oracle'].__getitem__)
    delta = [v for k in enumerate(MODES[winner]) for v in residual[k]]
    assert squared([dot(w, delta) for w in weights]) == metrics['oracle'][winner]
    return metrics


def summarize(rows, static):
    result = {}
    for name in ('uniform', 'static', *rows[0]):
        ids = [0 if name == 'uniform' else static if name == 'static'
               else min(range(len(MODES)), key=r[name].__getitem__) for r in rows]
        errors = [r['oracle'][i] for r, i in zip(rows, ids, strict=True)]
        baseline = [r['oracle'][0] for r in rows]
        result[name] = dict(sse_ratio=sum(errors) / sum(baseline),
                            switched=sum(i != 0 for i in ids),
                            worse=sum(a > b for a, b in zip(errors, baseline, strict=True)),
                            worst_row_sse_ratio=max(a / b for a, b in zip(errors, baseline, strict=True) if b))
    return result


def main(output):
    spec = json.loads(PROTOCOL.read_bytes())
    data = {}
    seen = set()
    for name, count in [('original', 48), ('disjoint', 385)]:
        raw, inputs, _, _, meta = captured(dict(spec, sample_rows=count))
        weights = [sum((quantize(p, 8) for p in blocks(w)), ()) for w in raw]
        tables = prepare(weights)
        records = {idx: evaluate(row, weights, tables)
                   for idx, row in zip(meta['selected'], inputs, strict=True) if idx not in seen}
        seen.update(records)
        rows = list(records.values())
        if name == 'original':
            static = min(range(len(MODES)), key=lambda j: sum(r['oracle'][j] for r in rows))
        summary = summarize(rows, static)
        print(name, len(rows), json.dumps(summary), flush=True)
        data[name] = dict(summary=summary, scores=records, exponent=meta['common_exponent'])
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(dict(modes=MODES, static=static, source=spec, groups=data)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
