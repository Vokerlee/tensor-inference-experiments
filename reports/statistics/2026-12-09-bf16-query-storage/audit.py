"""Audit preserved per-cell costs without importing experiment producers.

Checks every receipt and arithmetic boundary available in the capsule. It does
not rerun neural networks or claim to reconstruct original full activations
from cost statistics. Actual full-source serialization has separate receipts.
"""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def load_arrays(archive, name):
    raw = archive.read(name)
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def main():
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / manifest["archive"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["archive_sha256"]
    checked_cells = 0
    with ZipFile(BytesIO(raw)) as archive:
        assert sorted(archive.namelist()) == sorted(manifest["members"])
        for name, identity in manifest["members"].items():
            value = archive.read(name)
            assert len(value) == identity["bytes"]
            assert hashlib.sha256(value).hexdigest() == identity["sha256"]
        window = json.loads(archive.read("window/report.json"))
        continuation = json.loads(archive.read("continuation/report.json"))
        stream = json.loads(archive.read("stream/real-v1.json"))
        routing = json.loads(archive.read("stream/routing-v2.json"))
        assert all(row["status"] == "complete" for row in (window, continuation, stream, routing))
        assert all(len(row["calls"]) == 68 for row in (window, continuation, stream, routing))
        totals = {}
        widths = np.array([value.bit_length() for value in range(257)])
        cases = 0
        for wc, cc, sc, rc in zip(window["calls"], continuation["calls"], stream["calls"], routing["calls"], strict=True):
            assert len(wc["cases"]) == len(cc["cases"]) == len(sc["cases"]) == len(rc["cases"])
            assert len({call["source_archive_sha256"] for call in (wc, cc, sc, rc)}) == 1
            row_count, row_length = wc["shape"]
            for w, c, s, r in zip(wc["cases"], cc["cases"], sc["cases"], rc["cases"], strict=True):
                assert w["cell_size"] == c["cell_size"] == s["cell_size"] == r["cell_size"]
                size, nominal = w["cell_size"], w["nominal_cell_size"]
                assert nominal == c["nominal_cell_size"] == s["nominal_cell_size"]
                cells = row_count * (row_length // nominal if size == nominal else 1)
                assert cells == w["cells"] == c["cells"]
                assert w["values"] == c["values"] == cells * size
                data = load_arrays(archive, "window/" + w["arrays"])
                extra = load_arrays(archive, "continuation/" + c["arrays"])
                assert hashlib.sha256(archive.read("window/" + w["arrays"])).hexdigest() == w["arrays_sha256"]
                assert hashlib.sha256(archive.read("continuation/" + c["arrays"])).hexdigest() == c["arrays_sha256"]
                np.testing.assert_array_equal(data["maximum_word"], extra["maximum_word"])
                assert all(len(value) == cells for value in data.values())
                span = 2 + (size * (8 + data["exponent_span_width"]) + 7) // 8
                dictionary = 2 + data["unique_exponents"] + (size * (8 + widths[data["unique_exponents"] - 1]) + 7) // 8
                prices = np.stack((np.full(cells, 2 + 2 * size), span, dictionary), axis=-1)
                mode = np.argmin(prices, axis=-1)
                chosen = prices[np.arange(cells), mode]
                for actual, expected in ((data["span_bytes"], span), (data["dictionary_bytes"], dictionary),
                                         (data["lossless_bytes"], chosen), (data["lossless_mode"], mode)):
                    np.testing.assert_array_equal(actual, expected)
                query = np.full(cells, 2 + size * 11 // 8)
                formats = dict(raw=np.full(cells, 2 * size), query=query,
                               query_with_two_fp32_moments=query + 8, lossless=chosen)
                assert {key: int(value.sum()) for key, value in formats.items()} == w["totals"]
                for alignment, records in w["transfers"].items():
                    alignment = int(alignment)
                    for key, value in formats.items():
                        assert records[key] == dict(
                            independent_cell_bytes=int((((value + alignment - 1) // alignment) * alignment).sum()),
                            concatenated_bytes=int((int(value.sum()) + alignment - 1) // alignment * alignment))
                assert int(data["tail_count"].sum()) == w["discarded_values"]
                assert int(np.count_nonzero(data["tail_count"])) == w["cells_with_nonzero_tail"]
                assert int(np.count_nonzero(query < chosen)) == w["cells_query_smaller"]
                assert int(np.count_nonzero(query > chosen)) == w["cells_lossless_smaller"]
                assert int(np.count_nonzero(query == chosen)) == w["cells_equal"]
                z, e = extra["zero_count"], extra["extra_count"]
                assert np.all((0 <= e) & (e <= data["tail_count"]) & (data["tail_count"] <= z) & (z <= size))
                sidecar = np.where(e != 0, (z + 7) // 8 + e, 0)
                np.testing.assert_array_equal(sidecar, extra["sidecar_bytes"])
                active = e.reshape(row_count, -1) != 0
                row_payload = sidecar.reshape(row_count, -1).sum(axis=-1, dtype=np.int64)
                assert int(row_payload.max()) == c["row_arena_maximum"] <= 65535
                base_bytes = int(query.sum())
                ct = dict(base_bytes=base_bytes, uniform_twelve_bit_bytes=2 * cells + cells * size * 12 // 8,
                          sequential_storage_bytes=base_bytes + int(sidecar.sum()),
                          indexed_storage_bytes=base_bytes + int(sidecar.sum()) + 2 * cells + 4 * row_count,
                          coarse_read_bytes=base_bytes,
                          fine_read_bytes=base_bytes + int(sidecar.sum()) + 2 * int(active.sum()) + 4 * int(active.any(axis=1).sum()),
                          sidecar_payload_bytes=int(sidecar.sum()), index_storage_bytes=2 * cells + 4 * row_count)
                assert ct == c["totals"]
                assert s["indexed_storage_bytes"] == ct["indexed_storage_bytes"]
                assert s["coarse_read_bytes"] == ct["coarse_read_bytes"]
                assert s["fine_read_bytes"] == ct["fine_read_bytes"]
                assert all(r[key] == value for key, value in s.items())
                pattern = np.indices(active.shape).sum(axis=0) % 2 != 0
                requested = active & pattern
                mixed = base_bytes + int(sidecar.reshape(active.shape)[requested].sum()) + 2 * int(requested.sum()) + 4 * int(requested.any(axis=1).sum())
                assert mixed == r["routing"]["read_bytes"]
                assert int(requested.sum()) == r["routing"]["requested_continuation_cells"]
                assert r["routing"]["mismatches"] == 0
                for bits in (4, 8):
                    observation = c["clipped_queries"][str(bits)]
                    changes = extra[f"clipped_a{bits}_base_changes"]
                    assert observation["scalar_queries"] == cells * size
                    assert int(changes.sum()) == observation["base_mismatches"]
                    assert observation["extended_mismatches"] == 0
                    assert np.all((changes >= 0) & (changes <= e))
                    if bits == 4:
                        assert not np.any(changes)
                # Independently check the two zero-tail boundaries in this receipt.
                maximum = data["maximum_word"]
                a = (maximum.astype(np.uint32) << 16).view(np.float32)
                for offset, factor in ((1023, 1.0), (1151, 0.5)):
                    cutoff = np.maximum(maximum.astype(np.int32) - offset, 0).astype(np.uint32)
                    value = (cutoff << 16).view(np.float32)
                    scale = np.float32(np.float32(factor) * a / np.float32(127))
                    quotient = np.zeros_like(value)
                    np.divide(value, scale, out=quotient, where=scale != 0)
                    assert not np.any(np.rint(quotient))
                key = f"{wc['network']}/{wc['operation']}/g{nominal}"
                total = totals.setdefault(key, dict(cells=0, values=0, totals={}))
                total["cells"] += cells
                total["values"] += cells * size
                for name, number in ct.items():
                    total["totals"][name] = total["totals"].get(name, 0) + number
                checked_cells += cells
                cases += 1
        for key, actual in totals.items():
            expected = continuation["aggregates"][key]
            assert all(expected[field] == value for field, value in actual.items())
        initial = load_arrays(archive, "window-initial/call000-g32.npz")
        corrected = load_arrays(archive, "window/call000-g32-n32.npz")
        assert set(initial) == set(corrected)
        for key in initial:
            np.testing.assert_array_equal(initial[key], corrected[key])
    print(json.dumps(dict(status="complete", cases=cases, checked_cells=checked_cells,
                          no_producer_imports=True, full_source_replay=False,
                          scope="Every preserved cell cost, zero-tail boundary, source/stream identity relation and actual-read receipt; full source query execution is separately recorded.")))


if __name__ == "__main__":
    main()
