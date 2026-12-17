"""Check whether coupled route selection transfers to complete learned GEMM rows."""

import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from learned_gemm_causal_scales import PROTOCOL, captured, compile_kernel, dot, exact_norm_accept, output


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-learned-gemm-causal-scales"
N = 128
MODES = ("block", "lane")


def archived():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    payload = (PARENT / "evidence.zip").read_bytes()
    identity = sha256(payload).hexdigest()
    assert any(item["archive"] == "evidence.zip" and item["sha256"] == identity for item in manifest["files"])
    with ZipFile(PARENT / "evidence.zip") as archive:
        saved = json.loads(gzip.decompress(archive.read("learned-gemm-causal-scales.json.gz")))
    protocol = PROTOCOL.read_bytes()
    assert sha256(protocol).hexdigest() == saved["sha"]
    weights, inputs, bias, epsilon, source = captured(json.loads(protocol))
    assert source == saved["source"] and source["layer"] == "stages.1.blocks.0.mlp.fc2"
    records = {(r["row"], r["mode"]): r for r in saved["rows"] if r["width"] == 23}
    kernels = {name: compile_kernel(weights, name) for name in MODES}
    rows = []
    for index, input_ in enumerate(inputs):
        reference = [dot(row, input_) + offset for row, offset in zip(weights, bias, strict=True)]
        candidates = []
        for name in MODES:
            record = records[index, name]
            values = output(kernels[name], input_, record["solution"], bias)
            assert [exact_norm_accept(reference, values, epsilon, k) for k in (16, 32, 64)] == record["passes_original"]
            candidates.append(values)
        assert len(reference) == N and all(len(values) == N for values in candidates)
        rows.append((reference, *candidates))
    assert len(rows) == 48
    return rows, identity, source["selected"]


def graph():
    sites = list(product(range(2), repeat=3))
    rows = [tuple(range(i * N, (i + 1) * N)) for i in range(len(sites))]
    edges = []
    for i, site in enumerate(sites):
        for axis in range(3):
            if site[axis] == 0:
                target = tuple(value + int(d == axis) for d, value in enumerate(site))
                j = sites.index(target)
                edges.append((i, j, rows[i], rows[j]))
    return rows, edges


def study(compare):
    captured_rows, identity, order = archived()
    rows, edges = graph()
    groups = []
    for cohort in range(0, len(captured_rows), len(rows)):
        values = tuple([x for row in mode for x in row]
                       for mode in zip(*captured_rows[cohort:cohort + len(rows)], strict=True))
        tests = [dict(work=work, tests=compare(work, rows, edges, values)) for work in ((3, 3), (3, 6))]
        groups.append(dict(source_rows=order[cohort:cohort + len(rows)], cases=tests))
    return dict(capture=identity, cohorts=groups)
