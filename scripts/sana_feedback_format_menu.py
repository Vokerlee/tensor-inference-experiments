"""Enumerate the two-checkpoint SANA FP16/INT8 menu before scheduling it."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from grn_fc2_feedback_precision import relative
from sana_fc2_feedback_precision import (
    BLOCKS, CAPTURE, ROOT, SHAPE, WINDOW, fetch_tensor, layernorm, load_rows,
    open_tree, replay, residual,
)


ARCHIVE = ROOT / "reports/statistics/2026-12-20-sana-fc2-feedback-precision/result.json"
CUTS = (8, 16)
LIMIT = 1 / 256
N = SHAPE[0]
PANELS = N // WINDOW
MODES = ("fp16", "int8")
PATTERNS = [(first, second) for first in MODES for second in MODES]


def endpoints(call, weights):
    source, skip, gate, native = load_rows(call)
    wide, _ = replay(source, weights, (), "fp32")
    ref = residual(skip, wide, gate)
    arrays = []
    for mode in PATTERNS:
        projected, fallbacks = replay(source, weights, CUTS, mode)
        assert not any(any(items) for items in fallbacks)
        arrays.append(residual(skip, projected, gate).astype(np.float64))
    return ref.astype(np.float64), np.asarray(arrays), dict(
        block=call["block"], arrays_sha256=call["arrays_sha256"],
        archive_error=[relative(a, b) for a, b in zip(ref, residual(skip, native, gate), strict=True)],
    )


def features(ref, modes):
    centered = ref - np.mean(ref, axis=1, keepdims=True)
    ref_square = np.sum(centered**2, axis=1)
    ref_norm = np.sqrt(ref_square / N + 1e-6)
    ref_den = ref_square / ref_norm**2
    r = ref.reshape(-1, PANELS, WINDOW)
    c = centered.reshape(-1, PANELS, WINDOW)
    panels = modes.reshape(len(PATTERNS), -1, PANELS, WINDOW)
    values = np.stack((np.sum((panels - r)**2, axis=-1),
                       np.sum(panels, axis=-1),
                       np.sum(panels**2, axis=-1),
                       np.sum(panels*c, axis=-1)), axis=-1).transpose(2, 0, 1, 3)
    return values, np.sum(ref**2, axis=1), ref_norm, ref_den


def errors(sums, ref_square, ref_norm, ref_den):
    res = np.sqrt(sums[..., 0] / ref_square)
    centered = sums[..., 2] - sums[..., 1]**2 / N
    norm = np.sqrt(centered / N + 1e-6)
    diff = centered / norm**2 + ref_den - 2*sums[..., 3] / (norm*ref_norm)
    return res, np.sqrt(np.maximum(diff / ref_den, 0))


def panel_modes(ids):
    return ((ids[:, None] >> (2*np.arange(PANELS))) & 3).astype(np.int8)


def realized(modes, selected):
    return np.concatenate([modes[m, :, p*WINDOW:(p+1)*WINDOW]
                           for p, m in enumerate(selected)], axis=1)


def outcome(candidate, ref):
    rnorm = layernorm(ref)
    cnorm = layernorm(candidate)
    return np.asarray([[relative(a, b), relative(c, d)]
                       for a, b, c, d in zip(candidate, ref, cnorm, rnorm, strict=True)])


def count_mode(mode):
    count_8 = np.count_nonzero(mode & 2, axis=-1)
    count_16 = np.count_nonzero(mode & 1, axis=-1)
    # First maximize the worse of the two occupancies, then total savings,
    # then use the smallest pattern index. In the static physical model
    # every INT8 panel saves the same number of bytes at its checkpoint.
    rank = np.minimum(count_8, count_16) * (2*PANELS+1) + count_8 + count_16
    return count_8, count_16, rank


def search(ref, modes, cohorts):
    size = 4**PANELS
    count = len(ref)
    anchors = [np.arange(c["start"], c["stop"]) for c in cohorts]
    subsets = [*anchors, np.arange(count)]
    names = [c["arrays_sha256"] for c in cohorts] + ["all"]
    features_by_panel, *normalizers = features(ref, modes)
    frontier = {name: {} for name in names}
    row_rank = np.full(count, -1, dtype=int)
    row_mask = np.full(count, -1, dtype=int)
    for begin in range(0, size, 2048):
        ids = np.arange(begin, min(begin+2048, size))
        options = panel_modes(ids)
        n8, n16, ranks = count_mode(options)
        summed = np.zeros((len(ids), count, 4))
        for panel in range(PANELS):
            summed += features_by_panel[panel, options[:, panel]]
        res, norm = errors(summed, *normalizers)
        valid = (res <= LIMIT) & (norm <= LIMIT)
        scores = np.where(valid, ranks[:, None], -1)
        ix = np.argmax(scores, axis=0)
        better = scores[ix, np.arange(count)] > row_rank
        row_rank[better] = scores[ix, np.arange(count)][better]
        row_mask[better] = ids[ix][better]
        for name, subset in zip(names, subsets, strict=True):
            for ix in np.flatnonzero(valid[:, subset].all(axis=1)):
                key = (int(n8[ix]), int(n16[ix]))
                record = frontier[name].setdefault(key, dict(masks=0, example=int(ids[ix])))
                record["masks"] += 1
    assert np.all(row_mask >= 0)
    controls = []
    for name in names:
        choices = frontier[name]
        assert (0, 0) in choices
        table = []
        for (n8, n16), record in sorted(choices.items()):
            selected = panel_modes(np.array([record["example"]]))[0]
            direct = outcome(realized(modes, selected), ref)
            stats = [dict(passes=int(np.count_nonzero(np.max(direct[sub], axis=1) <= LIMIT)),
                          maximum=direct[sub].max(axis=0).tolist()) for sub in anchors]
            table.append(dict(n8=n8, n16=n16, **record, cohort=stats, pattern=selected.tolist()))
        best = max(table, key=lambda x: (min(x["n8"], x["n16"]), x["n8"] + x["n16"], -x["example"]))
        controls.append(dict(fit=name, best=best, frontier=table))
    selected = panel_modes(row_mask)
    joined = np.vstack([realized(modes[:, row:row+1], pattern)[0]
                        for row, pattern in enumerate(selected)])
    checked = outcome(joined, ref)
    assert np.max(checked) <= LIMIT
    individual = dict(patterns=selected.tolist(), errors=checked.tolist(),
                      counts=np.stack(count_mode(selected)[:2], axis=-1).tolist())
    return dict(enumerated=size, controls=controls, oracle=individual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    archived = json.loads(prior)
    manifest = (CAPTURE / "report.json.gz").read_bytes()
    capture = json.loads(gzip.decompress(manifest))
    assert sha256(manifest).hexdigest() == archived["capture_sha256"]
    checkpoint = capture["checkpoint"]
    url, size, header, parsed = open_tree(checkpoint)
    refs, modes, calls = [], [], []
    offset = 0
    for block in BLOCKS:
        entry = next(item for item in capture["weights"] if item["block"] == block)
        weights, evidence = fetch_tensor(entry, url, size, header, parsed)
        previous_weight = next(item for item in archived["weights"] if item["tensor"] == evidence["tensor"])
        assert evidence == previous_weight
        for record in (r for r in capture["calls"] if r["block"] == block):
            wide, candidates, identity = endpoints(record, weights)
            before = next(item for item in archived["results"] if item["arrays_sha256"] == identity["arrays_sha256"])
            homogeneous = {}
            for code, choice in enumerate(PATTERNS):
                checked = outcome(candidates[code], wide)
                if choice[0] == choice[1]:
                    original = before["outcomes"]["twice_8_16"]["modes"][choice[0]]
                    truth = np.asarray([[r["residual"], r["normalized"]] for r in original])
                    np.testing.assert_allclose(checked, truth, rtol=0, atol=1e-13)
                homogeneous["/".join(choice)] = dict(passes=int(np.count_nonzero(checked.max(axis=1) <= LIMIT)),
                                                      maximum=checked.max(axis=0).tolist())
            calls.append(dict(**identity, start=offset, stop=offset+len(wide), homogeneous=homogeneous))
            offset += len(wide)
            refs.append(wide)
            modes.append(candidates)
    result = dict(archive_sha256=sha256(prior).hexdigest(), tolerance=LIMIT, calls=calls,
                  **search(np.concatenate(refs), np.concatenate(modes, axis=1), calls))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for call, record in zip(calls, result["controls"][:-1], strict=True):
        print(call["block"], call["homogeneous"], record["best"], flush=True)
    print("ALL", result["controls"][-1]["best"], flush=True)


if __name__ == "__main__":
    main()
