"""Separate prefix feasibility, mass information and greedy choice."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from zipfile import ZipFile

from attention_selective_precision import probability_error
from attention_value_certificate import PROTOCOL, heads, interval, value_summary
from compare_attention_prefix_mass import DENOMINATOR, WIDTH, add


REPORTS = Path(__file__).resolve().parents[1] / "reports" / "statistics"


def archived(name, member):
    root = REPORTS / ("2026-12-" + name)
    archive_path = root / "evidence.zip"
    payload = archive_path.read_bytes()
    manifest = json.loads((root / "index.json").read_text())
    assert any(row["archive"] == archive_path.name and row["sha256"] == sha256(payload).hexdigest()
               for row in manifest["files"])
    with ZipFile(archive_path) as z:
        data = z.read(member)
    return json.loads(gzip.decompress(data) if member.endswith(".gz") else data)


def block_data(p, values):
    for start in range(0, len(p), WIDTH):
        source = p[start:start + WIDTH]
        v = values[start:start + WIDTH]
        errors = probability_error(source, 4, "nearest")
        lo, hi = interval(errors, [value_summary(v, range(len(v)))], True)
        yield len(source), sum(source), (*hi, *(-v for v in lo)), errors


def budget_profiles(masses, vmax):
    prefix = list(accumulate(masses))
    total = prefix[-1]

    def convert(masses):
        return [mass * vmax // DENOMINATOR for mass in masses]

    return dict(
        prefix=convert(prefix),
        half=convert(max(mass, total // 2) for mass in prefix),
        known=convert([total] * len(prefix)),
        terminal=[None] * (len(prefix) - 1) + convert([total]),
    )


def optimize(weights, vectors, caps):
    size = len(weights)
    zero = (0,) * len(vectors[0])
    unused = [0] * (size + 1)
    suffix_min = [zero] * (size + 1)
    score, mask, visits = -1, (), 0

    for j in range(size - 1, -1, -1):
        unused[j] = unused[j + 1] + weights[j]
        suffix_min[j] = add(suffix_min[j + 1], tuple(min(x, 0) for x in vectors[j]))

    def visit(i, total, state, selection):
        nonlocal score, mask, visits
        visits += 1
        if total + unused[i] <= score:
            return
        if any(s + rest > caps[-1] for s, rest in zip(state, suffix_min[i], strict=True)):
            return
        if i == size:
            score, mask = total, selection
            return
        use = add(state, vectors[i])
        if caps[i] is None or max(use) <= caps[i]:
            visit(i + 1, total + weights[i], use, (*selection, True))
        if caps[i] is None or max(state) <= caps[i]:
            visit(i + 1, total, state, (*selection, False))

    visit(0, 0, zero, ())
    assert len(mask) == size
    return dict(positions=score, mask=mask, visits=visits)


def brute(weights, vectors, caps):
    best = 0
    for include in product((False, True), repeat=len(weights)):
        totals = [0] * len(vectors[0])
        for n, selected in enumerate(include):
            if selected:
                for j, v in enumerate(vectors[n]):
                    totals[j] += v
            if caps[n] is not None and max(totals) > caps[n]:
                break
        else:
            best = max(best, sum(w for w, bit in zip(weights, include, strict=True) if bit))
    return best


def verify(p, values, vmax, data, mask, caps):
    error_stream = [e if selected else 0
                    for block, selected in zip(data, mask, strict=True)
                    for e in block[3]]
    end = 0
    state = (0,) * len(data[0][2])
    for (width, _, vector, _), narrow, cap in zip(data, mask, caps, strict=True):
        end += width
        if narrow:
            state = add(state, vector)
        if cap is not None:
            assert max(state) <= cap
    exact = [sum(e * v for e, v in zip(error_stream, column, strict=True))
             for column in zip(*values, strict=True)]
    assert max(map(abs, exact)) * DENOMINATOR <= sum(p) * vmax


def main():
    old = archived("16-attention-selective-precision", "summary.json.gz")
    previous = {
        (tuple(row["head"]), row["query"]): next(
            item["best"]["signed"][0] for item in row["budgets"] if item["denominator"] == DENOMINATOR)
        for row in old["cases"] if row["method"] == "nearest" and row["width"] == WIDTH
    }
    replay = json.loads((REPORTS / "2026-12-20-attention-prefix-mass" / "result.json").read_text())
    greedy = {(tuple(row["head"]), row["query"]): row["modes"] for row in replay["rows"]}
    totals = Counter()
    rows = []
    for head, probs, values, _, _ in heads(json.loads(PROTOCOL.read_text())):
        vmax = max(max(map(abs, row)) for row in values)
        for query, p in enumerate(probs):
            key = tuple(head), query
            widths, masses, vectors, errors = map(tuple, zip(*block_data(p, values)))
            data = tuple(zip(widths, masses, vectors, errors, strict=True))
            options = {}
            for mode, caps in budget_profiles(masses, vmax).items():
                result = optimize(widths, vectors, caps)
                verify(p, values, vmax, data, result["mask"], caps)
                tiny = budget_profiles(masses[:5], vmax)[mode]
                assert optimize(widths[:5], vectors[:5], tiny)["positions"] == brute(
                    widths[:5], vectors[:5], tiny
                )
                options[mode] = result
                totals[mode] += result["positions"]
            prefix, half, known, terminal = (options[k]["positions"] for k in ("prefix", "half", "known", "terminal"))
            assert prefix <= half <= known <= terminal
            score = greedy[key]
            present = score["signed"].get("positions", 0)
            full = score["known"].get("positions", 0)
            assert present <= prefix and full <= known
            assert terminal * 28 == previous[key], (key, terminal, previous[key])
            totals["greedy_prefix"] += present
            totals["greedy_known"] += full
            rows.append(dict(head=head, query=query, greedy_prefix=present, greedy_known=full, menus=options))
    assert len(rows) == 48
    print(json.dumps(dict(totals=totals, rows=rows), indent=2))


if __name__ == "__main__":
    main()
