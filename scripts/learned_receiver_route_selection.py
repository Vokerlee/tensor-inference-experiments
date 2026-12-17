"""Replay coupled tile decisions with archived finite convolution outputs."""

import argparse
from hashlib import sha256
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from binary_receiver_cut import controls
from gemm_receiver_route_selection import study as gemm_study
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES, load_array
from parametric_receiver_admission import common_integer_lattice
from receiver_route_objective import check_materialized, compile_receiver, solve
from receiver_sign_information import sign_controls
from receiver_switch_phase import phase_control


LEDGER = f"{CAPTURE}/report.json.gz"
SHAPE = (2, 4, 4)


def tile_graph(channels):
    tiles = list(product(range(2), repeat=3))

    def indices(t, y, x, sites):
        return tuple(channel * 32 + t * 16 + (2 * y + row) * 4 + 2 * x + col
                     for channel in range(channels) for row, col in sites)

    sites = tuple(product(range(2), repeat=2))
    positions = [indices(*tile, sites) for tile in tiles]
    assert sorted(i for row in positions for i in row) == list(range(32 * channels))
    graph = []
    for i, tile in enumerate(tiles):
        for dimension in range(3):
            if tile[dimension]:
                continue
            other = tuple(v + (j == dimension) for j, v in enumerate(tile))
            if dimension == 0:
                left = right = sites
            elif dimension == 1:
                left, right = ((1, 0), (1, 1)), ((0, 0), (0, 1))
            else:
                left, right = ((0, 1), (1, 1)), ((0, 0), (1, 0))
            graph.append((i, tiles.index(other), indices(*tile, left), indices(*other, right)))
    assert len(graph) == 12
    return positions, graph


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def regions():
    manifest = json.loads((ARCHIVE / "evidence.json").read_bytes())
    frozen = {entry["archive"]: entry["sha256"] for entry in manifest["files"]}
    ledger_index = json.loads((ARCHIVE / "index.json").read_bytes())
    ledger_path = ARCHIVE / LEDGER
    assert sha(ledger_path) == next(item["archive_sha256"] for item in ledger_index["files"]
                                    if item["archive"] == LEDGER)
    ledger = json.loads(gzip.decompress(ledger_path.read_bytes()))
    for operator in ledger["operators"]:
        number = operator["operator"]
        path = f"{CAPTURE}/operator{number:03d}-outputs.npz"
        assert sha(ARCHIVE / path) == frozen[path] == operator["arrays_sha256"]
        with ZipFile(ARCHIVE / path) as archive:
            dims, reference = load_array(archive, "reference_fp64", "<f8")
            modes = [load_array(archive, name + "__output", "<f4") for name in SCHEMES]
        samples, channels = dims[:2]
        assert dims[2:] == SHAPE and all(shape == dims for shape, _ in modes)
        assert samples == operator["samples"] and channels == operator["outputs"]
        counts = {row["scheme"]: row["integer_partial_vectors"] for row in operator["schemes"]}
        work = tuple(counts[name] // (8 * samples) for name in SCHEMES)
        assert all(w * 8 * samples == counts[name] for w, name in zip(work, SCHEMES, strict=True))
        positions, graph = tile_graph(channels)
        width = 32 * channels
        for region in range(samples):
            selected = slice(region * width, (region + 1) * width)
            original, im2col, winograd = common_integer_lattice(
                (reference[selected], *(values[selected] for _, values in modes)))
            yield number, region, work, positions, graph, (original, im2col, winograd)


def compare(work, positions, graph, vectors):
    tests = []
    for receiver in ("identity", "joined", "relu-joined"):
        active = vectors if receiver != "relu-joined" else [[max(0, v) for v in x] for x in vectors]
        edges = [] if receiver == "identity" else graph
        reference, *modes = active
        compiled = compile_receiver(reference, modes, positions, edges)
        check_materialized(reference, modes, positions, edges, compiled)
        for switch in ((0,) if not edges else (0, max(1, max(work) // 4))):
            tests.append(dict(receiver=receiver, switch=switch, **solve(compiled, work, switch)))
    return tests


def study():
    checked = controls()
    witness = compile_receiver((100, 100), ((103, 104), (100, 100)),
                               ((0,), (1,)), ((0, 1, (0,), (1,)),))
    result = solve(witness, (1, 2), 0)
    first = result["constraints"][0]
    assert first == dict(divisor=32, work=3, fixed=4, unsupported=True)
    rows = [dict(operator=operator, region=region, work=work, tests=compare(work, tiles, graph, vectors))
            for operator, region, work, tiles, graph, vectors in regions()]
    assert len(rows) == 232 and len({row["operator"] for row in rows}) == 45
    return dict(controls=checked, witness=result, phase_control=phase_control(), sign_controls=sign_controls(),
                convolution=rows, gemm=gemm_study(compare))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    results = study()
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(json.dumps(results, allow_nan=False).encode(), mtime=0))
    print("Verified", len(results["convolution"]), "convolution regions.", flush=True)


if __name__ == "__main__":
    main()
