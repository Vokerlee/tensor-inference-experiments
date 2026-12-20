"""Audit signed partial projections as evidence for compressing a live LTX skip."""

import argparse
import gzip
from hashlib import sha256
import json
from itertools import product
from pathlib import Path
import struct
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import numpy as np

from array_evidence_audit import digest, round_bf16
from bounded_remote_parameters import decode, fetch_range
from ltx_skip_precursor_bound import (
    ALIGNED, CAPS, DIVISORS, GROUP, LANES, NATIVE, PROBE, WORD, choose, lattice, load, quantize,
    record_key, rounded_gap, stored_upper, upper,
)
from projection_probe_data import fixed_weight


SELECTION = {"attention": ((0, 3, "self_attention_out"), (49, 3, "self_attention_out")),
             "ffn": ((0, 15, "ffn_last"), (24, 15, "ffn_last"))}
PANELS = (0, 31)
INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"


class MetadataOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def shard_identity(url):
    request = Request(url, method="HEAD")
    try:
        with build_opener(MetadataOnly()).open(request, timeout=30) as reply:
            return reply.headers["ETag"].strip('"')
    except HTTPError as reply:
        if reply.code not in (301, 302, 307, 308) or "X-Linked-Etag" not in reply.headers:
            raise
        return reply.headers["X-Linked-Etag"].strip('"')


def download(native, weight_key, shape):
    base = f"https://huggingface.co/{native['repository']}"
    rev = native["revision"]
    with urlopen(f"{base}/resolve/{rev}/{INDEX}", timeout=30) as response:
        payload = response.read(1024**2 + 1)
    assert len(payload) <= 1024**2
    assert sha256(payload).hexdigest() == native["checkpoint_files_sha256"][INDEX]
    path = "transformer/" + json.loads(payload)["weight_map"][weight_key]
    url = f"{base}/resolve/{rev}/{path}"
    identity = shard_identity(url)
    assert identity == native["checkpoint_files_sha256"][path]
    length, = struct.unpack("<Q", fetch_range(url, 0, 8))
    assert 0 < length < 1024**2
    header = fetch_range(url, 8, length)
    entry = json.loads(header)[weight_key]
    assert entry["shape"] == shape and entry["dtype"] == "BF16"
    k = shape[1]
    lower, end = entry["data_offsets"]
    assert end - lower == 2 * shape[0] * k
    panels, receipts = {}, []
    for panel in PANELS:
        size = 2 * LANES * k
        start = 8 + length + lower + size * panel
        assert size <= 4 * 1024**2 and (panel + 1) * LANES <= shape[0]
        raw = fetch_range(url, start, size)
        receipts.append(dict(panel=panel, offset=start, bytes=size, sha256=sha256(raw).hexdigest()))
        panels[panel], _ = fixed_weight(decode(raw, dict(dtype="BF16", shape=[LANES, k])).T)
    return panels, dict(path=path, header_sha256=sha256(header).hexdigest(), lfs_oid=identity,
                        ranges=receipts)


def accumulated(source, weights):
    k = source.shape[1]
    cuts = (k // 2, 7 * k // 8, k)
    assert all(c % GROUP == 0 for c in cuts)
    partial = np.zeros((len(source), LANES), dtype=np.float32)
    result = {}
    low = np.finfo(np.float32).tiny
    for i, weight in enumerate(weights):
        product = source[:, i:i + 1] * weight
        narrowed = product.astype(np.float32)
        assert np.all(narrowed.astype(np.float64) == product)
        assert np.all((product == 0) | (abs(product) >= low))
        np.add(partial, narrowed, out=partial)
        assert np.all((partial == 0) | (abs(partial) >= low))
        if i + 1 in cuts:
            result[i + 1] = partial.copy()
    return result


def interval_radius(source, weights, prefix, cut):
    # The per-group weight constants are shared by all columns
    # in the panel. Runtime accumulation is a scalar sum, one
    # multiply per unread K256 group.
    k = source.shape[1]
    norms = stored_upper(upper(np.sqrt(upper(np.sum(source.reshape(len(source), -1, GROUP)**2, axis=2)))))
    panels = weights.reshape(-1, GROUP, LANES)
    weight_norms = stored_upper(upper(np.sqrt(upper(np.max(np.sum(panels**2, axis=1), axis=1)))))
    tail = cut // GROUP
    magnitude = upper(np.sum(upper(norms[:, tail:] * weight_norms[None, tail:]), axis=1))
    u = 2.0**-24
    gamma = (k - cut) * u / (1 - (k - cut) * u)
    return upper(magnitude[:, None] + gamma * (abs(prefix).astype(np.float64) + magnitude[:, None]))


def gate_interval(prefix, radius, gate):
    low = round_bf16(np.nextafter(prefix - radius, -np.inf)).astype(np.float64) * gate
    high = round_bf16(np.nextafter(prefix + radius, np.inf)).astype(np.float64) * gate
    return round_bf16(np.minimum(low, high)), round_bf16(np.maximum(low, high))


def finite_gap(raw, narrow, low, high, continuations):
    assert raw.shape == narrow.shape == low.shape == high.shape
    gaps = np.empty(raw.size, dtype=np.float64)
    work = zip(raw.flat, narrow.flat, low.flat, high.flat, strict=True)
    for i, (x, y, a, b) in enumerate(work):
        left = np.searchsorted(continuations, a, side="left")
        right = np.searchsorted(continuations, b, side="right")
        assert right > left
        gaps[i] = rounded_gap(x, y, continuations[left:right]).max(initial=0)
    return gaps.reshape(raw.shape)


def cap_range(low, high):
    cap = np.asarray(CAPS)[np.minimum(len(CAPS) - 1, np.searchsorted(
        CAPS, np.max(np.maximum(abs(low), abs(high)), axis=1), side="left"))]
    cap = np.where(np.max(np.maximum(abs(low), abs(high)), axis=1) > CAPS[-1],
                   np.finfo(np.float32).max, cap)[:, None]
    return np.broadcast_to(-cap, low.shape), np.broadcast_to(cap, high.shape)


def wait_cost(k, cut, size):
    # Deliberately optimistic: certificate and encode arithmetic
    # are free, and the producer exposes the current accumulator.
    # A saved slot is usable only after the old BF16 read and the
    # packed write. The late reader then still fetches the payload.
    source_read = (WORD + 255) // 256
    packed_write = (size + 255) // 256
    commit = cut // 128 + source_read + packed_write
    return dict(observed=cut // 128, earliest_release=commit, receiver=k // 128,
                optimistic_reuse=max(0, k // 128 - commit), peak_before_release=WORD + size,
                raw_traffic=WORD, converted_traffic=WORD + 2 * size)


def modes(skip, gate, source, weight, parts, previous, continuations):
    k = source.shape[1]
    raw_final = parts[k].astype(np.float64)
    product = round_bf16(round_bf16(raw_final).astype(np.float64) * gate)
    raw_square = np.sum(skip.astype(np.float64)**2, axis=1)
    prior_peak = previous
    limits = {"norm": cap_range(-prior_peak, prior_peak), "late_peak": cap_range(-abs(product), abs(product)),
              "oracle": (product, product)}
    for cut, partial in parts.items():
        if cut == k:
            continue
        radius = interval_radius(source, weight, partial, cut)
        lo, hi = gate_interval(partial.astype(np.float64), radius, gate)
        assert np.all(lo <= product) and np.all(product <= hi)
        limits[f"signed/{cut}"] = lo, hi
        limits[f"capped/{cut}"] = cap_range(lo, hi)
    result = {key: {} for key in limits}
    actual = {}
    for fmt, cap in ((1, 127), (2, 7)):
        narrow = quantize(skip, cap)
        target = np.sum(rounded_gap(skip, narrow, product)**2, axis=1)
        actual[fmt] = target
        for key, (lo, hi) in limits.items():
            error = np.sum(finite_gap(skip, narrow, lo, hi, continuations)**2, axis=1)
            assert np.all(error >= target)
            result[key][fmt] = error
    picks = {}
    for key, possible in result.items():
        for divisor in DIVISORS:
            budget = raw_square / divisor**2
            path = np.where(possible[2] <= budget, 2, np.where(possible[1] <= budget, 1, 0))
            assert all(not fmt or actual[fmt][i] <= budget[i] for i, fmt in enumerate(path))
            picks.setdefault(key, {})[divisor] = path.tolist()
    fixed = {divisor: {fmt: (error <= raw_square / divisor**2).tolist() for fmt, error in actual.items()}
             for divisor in DIVISORS}
    return dict(modes=picks, exact_pass=fixed,
                errors={key: {fmt: error.tolist() for fmt, error in variants.items()}
                        for key, variants in result.items()},
                timing={cut: {fmt: wait_cost(k, cut, ALIGNED[fmt]) for fmt in (1, 2)}
                        for cut in parts if cut < k})



def combined_rows(rows, all_skip):
    """Reuse the original row budget, with all untested panels exact."""
    row_sq = np.sum(all_skip.astype(np.float64)**2, axis=1)
    methods = rows[0]["errors"]
    cases = {}
    actual = np.asarray([np.stack((np.zeros(len(row_sq)), row["errors"]["oracle"][1],
                                  row["errors"]["oracle"][2]), axis=1) for row in rows])
    assert len(rows) == len(PANELS)
    for divisor in DIVISORS:
        budget = row_sq / divisor**2
        menus = {}
        for key in methods:
            forecast = np.asarray([np.stack((np.zeros(len(row_sq)), row["errors"][key][1],
                                           row["errors"][key][2]), axis=1) for row in rows])
            plans = []
            for j, limit in enumerate(budget):
                size, (_, path) = choose(forecast[:, j, :], limit)
                achieved = sum(float(actual[i, j, code]) for i, code in enumerate(path))
                assert achieved <= limit
                plans.append(dict(bytes=size, codes=path, squared_error=achieved))
            menus[key] = plans
        fixed = [{"codes": path, "bytes": sum(ALIGNED[mode] for mode in path),
                  "passes": (sum(actual[i, :, mode] for i, mode in enumerate(path)) <= budget).tolist()}
                 for path in product(range(len(ALIGNED)), repeat=len(rows))]
        cases[divisor] = dict(menus=menus, fixed=fixed)
    return cases


def run(section):
    npath = NATIVE / "report.json.gz"
    ppath = PROBE / "report.json.gz"
    native = json.loads(gzip.decompress(npath.read_bytes()))
    probe = json.loads(gzip.decompress(ppath.read_bytes()))
    assert probe["capture_report_sha256"] in (digest(npath), sha256(gzip.decompress(npath.read_bytes())).hexdigest())
    calls = {record_key(row): row for row in native["calls"]}
    diagonal = {record_key(row): row for row in probe["calls"]}
    cohort = SELECTION[section]
    weight_key = calls[cohort[0]]["checkpoint_key"]
    shape = next(row["shape"] for row in native["weights"] if row["checkpoint_key"] == weight_key)
    panels, receipts = download(native, weight_key, shape)
    continuations = np.sort(lattice())
    results = []
    row_results = []
    for key in cohort:
        entry, observed = calls[key], diagonal[key]
        source, skip, gate = load(NATIVE, entry, ("source_rows", "skip_rows", "gate_rows"))
        saved, = load(PROBE, observed, ("reference_projection",))
        source = source.astype(np.float64)
        tested = []
        for panel, weight in panels.items():
            cut = slice(panel * LANES, (panel + 1) * LANES)
            x, g = skip[:, cut], gate[:, cut].astype(np.float64)
            reference = source @ weight
            assert np.allclose(reference, saved[:, cut], rtol=2e-10, atol=2e-10)
            parts = accumulated(source, weight)
            prior = interval_radius(source, weight, np.zeros_like(reference), 0)
            bounds = gate_interval(np.zeros_like(reference), prior, np.max(abs(g), axis=1)[:, None])[1]
            data = modes(x, g, source, weight, parts, bounds, continuations)
            tested.append(data)
            matches = np.count_nonzero(round_bf16(parts[source.shape[1]]) == round_bf16(saved[:, cut]))
            results.append(dict(key=key, panel=panel, archived_bf16_match=int(matches), lanes=reference.size,
                                native_sha256=entry["arrays_sha256"], probe_sha256=observed["arrays_sha256"], **data))
        row_results.append(dict(key=key, combined=combined_rows(tested, skip)))
    return dict(section=section, k=shape[1], tensors=receipts, cases=results, rows=row_results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SELECTION, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.case), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
