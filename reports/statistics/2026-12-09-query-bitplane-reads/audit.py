"""Independent NumPy-only full replay; imports no bitplane producer or Torch."""

import hashlib
from io import BytesIO
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DIRECTORY = Path(__file__).resolve().parent
EXP = DIRECTORY.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floating(words):
    return (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)


def integer(values, scale):
    quotient = np.zeros_like(values)
    np.divide(values, scale[..., None], out=quotient, where=scale[..., None] != 0)
    return np.clip(np.rint(quotient), -127, 127).astype(np.int16)


def powers(maximum):
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / 127, 1.)
    mantissa, exponent = np.frexp(ideal)
    exponent -= mantissa == .5
    return np.ldexp(np.ones_like(maximum), exponent).astype(np.float32), exponent


def transactions(ids, width, mask, units):
    """Deduplicate row-tagged line identities, then histogram their row tags.

    The producer sorts each row and counts transitions instead. These keys
    are constructed from independently generated source-byte addresses.
    """
    rows = int(np.prod(ids.shape[:-1]))
    address = (ids[..., None].astype(np.int64) * width + np.arange(width)).reshape(rows, -1)
    allowed = np.ones(address.shape, bool) if mask is None else mask.reshape(address.shape)
    answer = []
    for unit in units:
        line = address // unit
        stride = int(line.max()) + 1
        tagged = np.arange(rows, dtype=np.int64)[:, None] * stride + line
        identities = np.unique(tagged[allowed])
        answer.append(np.bincount(identities // stride, minlength=rows))
    return np.stack(answer, axis=-1).reshape(*ids.shape[:-1], len(units))


def main():
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    raw = (DIRECTORY / manifest["archive"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["archive_sha256"]
    evidence = ZipFile(BytesIO(raw))
    assert set(evidence.namelist()) == set(manifest["members"])
    for name, metadata in manifest["members"].items():
        data = evidence.read(name)
        assert len(data) == metadata["bytes"] and hashlib.sha256(data).hexdigest() == metadata["sha256"]
    report_bytes = evidence.read("report.json")
    report = json.loads(report_bytes)
    assert report["parent_sha256"] == sha(EXP / manifest["parent_manifest"])
    assert report["source_sha256"] == manifest["source_sha256"]
    for name, expected in manifest["source_sha256"].items():
        assert sha(EXP / "scripts" / name) == expected
    assert report["status"] == "complete" and len(report["operators"]) == 48
    units = report["units"]
    queries = values_checked = arrays_checked = 0
    for number, row in enumerate(report["operators"]):
        source = EXP / row["source"]
        archive = evidence.read(row["arrays"])
        assert sha(source) == row["source_sha256"] and hashlib.sha256(archive).hexdigest() == row["sha256"]
        with np.load(source, allow_pickle=False) as data:
            patches = data["patches"]
        samples, channels = patches.shape[:2]
        size = gcd(channels, 256)
        original = patches.transpose(0, 2, 3, 1).reshape(samples, -1, size)
        atoms = original.shape[1]
        words = (original.view(np.uint32) >> 16).astype(np.uint16)
        magnitude = words & 32767
        maximum = magnitude.max(axis=-1)
        base = np.maximum(maximum.astype(np.int32) - 1023, 0)
        delta = np.maximum(magnitude.astype(np.int32) - base[..., None], 0)
        signed = delta * np.where(words & 32768, -1, 1)
        high = np.floor_divide(signed, 8)
        bound = np.minimum(maximum.astype(np.int32), 1023)[..., None]
        endpoint_values = []
        for endpoint in (signed, np.maximum(-bound, high * 8), np.minimum(bound, high * 8 + 7)):
            index = np.where(endpoint == 0, 0, base[..., None] + np.abs(endpoint))
            endpoint_values.append(floating(index | np.where(endpoint < 0, 32768, 0)))
        pot_step, fine_exponent = powers(floating(maximum))
        pot_codes = integer(original, pot_step)
        normalized = original.astype(np.float64) / pot_step[..., None]
        residue = normalized - pot_codes
        lowbit = pot_codes & (-pot_codes)
        side = (residue > 0) | ((residue == 0) & ((pot_codes & (lowbit << 1)) != 0))
        grid = np.arange(atoms, dtype=np.int32).reshape(6, 6, channels // size)
        windows = np.stack([grid[y:y + 3, x:x + 3].ravel() for y in range(4) for x in range(4)])
        global_ids = np.arange(samples * atoms, dtype=np.int32).reshape(samples, atoms)
        widths = dict(header=2, raw=2 * size, packed11=11 * size // 8, high=size,
                      fine_full=3 * size // 8, fine_selected=3 * size // 8,
                      pot_side_full=size // 8, pot_side_selected=size // 8)
        union = {scope: dict(active=np.zeros((samples, atoms), bool),
                             fine=np.zeros((samples, atoms, size * 3 // 8), bool),
                             pot=np.zeros((samples, atoms, size // 8), bool))
                 for scope in ("all", "mixed")}
        totals = {scope: dict(queries=0, query_values=0, uncertain_values=0, pot_tie_values=0)
                  for scope in union}
        with np.load(BytesIO(archive), allow_pickle=False) as stored:
            names = set()
            def same(name, actual):
                nonlocal arrays_checked
                np.testing.assert_array_equal(stored[name], actual)
                names.add(name)
                arrays_checked += 1
            same("source_maximum_words", maximum)
            for group, start in enumerate(range(0, windows.shape[-1], 256 // size)):
                ids = windows[:, start:start + 256 // size]
                same(f"g{group}_atom_ids", ids)
                shape = (samples, 16, -1)
                reference_values = original[:, ids].reshape(shape)
                scale = np.float32(np.abs(reference_values).max(axis=-1) / np.float32(127))
                direct = integer(reference_values, scale)
                retained, lo, hi = [integer(value[:, ids].reshape(shape), scale)
                                    for value in endpoint_values]
                np.testing.assert_array_equal(direct, retained)
                assert np.all(lo <= direct) and np.all(direct <= hi)
                uncertain = (lo != hi).reshape(samples, 16, ids.shape[-1], size)
                same(f"g{group}_uncertain_lanes", np.packbits(uncertain, axis=-1, bitorder="little"))
                same(f"g{group}_uncertain_counts", uncertain.sum(axis=(-2, -1)))
                fine_bytes = np.repeat(uncertain.reshape(samples, 16, ids.shape[-1], -1, 8)
                                       .any(axis=-1)[..., None, :], 3, axis=-2)
                fine_bytes = fine_bytes.reshape(samples, 16, ids.shape[-1], -1)
                source_maximum = floating(maximum)[:, ids].max(axis=-1)
                late_step, coarse_exponent = powers(source_maximum)
                shift = np.where(maximum[:, ids] > 0,
                                 coarse_exponent[..., None] - fine_exponent[:, ids], 0).clip(0, 8)
                codes = pot_codes[:, ids]
                divisor = 1 << shift[..., None]
                integer_base = np.floor_divide(codes, divisor)
                remainder = codes - integer_base * divisor
                ties = (shift[..., None] > 0) & (2 * remainder == divisor)
                same(f"g{group}_pot_tie_lanes", np.packbits(ties, axis=-1, bitorder="little"))
                same(f"g{group}_pot_tie_counts", ties.sum(axis=(-2, -1)))
                refined = integer_base + ((2 * remainder > divisor) |
                                           (ties & side[:, ids]))
                np.testing.assert_array_equal(refined.reshape(shape), integer(reference_values, late_step))
                pot_bytes = ties.reshape(samples, 16, ids.shape[-1], -1, 8).any(axis=-1)
                counts = {}
                for stream, width in widths.items():
                    selected = fine_bytes if stream == "fine_selected" else pot_bytes if stream == "pot_side_selected" else None
                    count = transactions(global_ids[:, ids], width, selected, units)
                    same(f"g{group}_lines_{stream}", count)
                    counts[stream] = count
                mixed = np.any(ids // (channels // size) != (ids[:, :1] // (channels // size)), axis=-1)
                for scope, state in union.items():
                    included = np.ones(16, bool) if scope == "all" else mixed
                    total = totals[scope]
                    total["queries"] += samples * int(included.sum())
                    total["query_values"] += samples * int(included.sum()) * reference_values.shape[-1]
                    total["uncertain_values"] += int(uncertain[:, included].sum())
                    total["pot_tie_values"] += int(ties[:, included].sum())
                    for stream, count in counts.items():
                        for u, unit in enumerate(units):
                            key = f"cold_{stream}_u{unit}"
                            total[key] = total.get(key, 0) + int(count[:, included, u].sum()) * unit
                    for w in np.flatnonzero(included):
                        for a, atom in enumerate(ids[w]):
                            state["active"][:, atom] = True
                            state["fine"][:, atom] |= fine_bytes[:, w, a]
                            state["pot"][:, atom] |= pot_bytes[:, w, a]
                queries += samples * 16
                values_checked += reference_values.size
            for scope, state in union.items():
                same(f"{scope}_unique_active_atoms", np.packbits(state["active"], axis=-1, bitorder="little"))
                same(f"{scope}_unique_fine_bytes", np.packbits(state["fine"], axis=-1, bitorder="little"))
                same(f"{scope}_unique_pot_bytes", np.packbits(state["pot"], axis=-1, bitorder="little"))
                for stream, width in widths.items():
                    mask = state["fine"] if stream == "fine_selected" else state["pot"] if stream == "pot_side_selected" else np.broadcast_to(state["active"][..., None], (samples, atoms, width))
                    counts = transactions(global_ids, width, mask, units)
                    same(f"{scope}_unique_lines_{stream}", counts)
                    for u, unit in enumerate(units):
                        totals[scope][f"unique_{stream}_u{unit}"] = int(counts[:, u].sum()) * unit
                assert totals[scope] == row["totals"][scope]
            assert names == set(stored.files), (names ^ set(stored.files))
        print(json.dumps(dict(operator=number, audited_arrays=len(names))), flush=True)
    result = dict(status="complete", operators=48, queries=queries, scalar_queries=values_checked,
                  audited_arrays=arrays_checked, report_sha256=hashlib.sha256(report_bytes).hexdigest(),
                  source_sha256=sha(Path(__file__)))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
