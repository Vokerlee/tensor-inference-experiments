"""Audit canonical coefficient identities, replacement and service on LTX geometry."""

import argparse
import io
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-weight-contexts-20261216/protocol.json'
BASIS = (((1, 0, 0), 1), ((0, 1, 0), 1), ((0, 0, 1), 1))
G = (BASIS[0], ((1, 1, 1), 2), ((1, -1, 1), 2), BASIS[2])


def derive(mask, z, panel, canonical):
    axes = [(mask >> axis) & 1 for axis in range(3)]
    choices = [(G if transformed else BASIS) for transformed in axes]
    plain = [axis for axis in range(3) if not axes[axis]]
    enabled = [axis for axis in range(3) if axes[axis]]
    # Use dense 3D coefficient tables as context identities, with a
    # common denominator. The producer uses symbolic per-axis labels.
    result = {}
    for coordinates in product(*choices):
        dense = tuple(a * b * c for a, b, c in product(*(axis[0] for axis in coordinates)))
        denom = 2 ** sum(axis[1] == 2 for axis in coordinates)
        key = (panel, (dense, denom)) if canonical else (panel, mask, (dense, denom))
        result.setdefault(tuple(coordinates[axis] for axis in enabled), {})[
            tuple(coordinates[axis] for axis in plain)] = key
    multiplier = (1 if axes[0] else z) * (1 if axes[1] else 2) * (1 if axes[2] else 2)
    recipes = [tuple(group.values()) for group in result.values()]
    return recipes * multiplier, (0, 4, 24, 112)[len(enabled)] * multiplier


def audit_schedules(protocol, call):
    _, outputs, _, height, width = call['output_shape']
    sites, panels = height * width // 4, outputs // 128
    recipes = {(mask, z, panel, layout): derive(mask, z, panel, layout == 'canonical')
               for mask, z, panel, layout in product(range(8), (1, 2), range(panels), protocol['layouts'])}
    for name, cohort, layout in product(protocol['modes'], protocol['cohort_sizes'], protocol['layouts']):
        base, tail, fraction = protocol['modes'][name]
        batches = []
        phase = 0
        for panel in range(panels):
            for _ in range(0, sites, cohort):
                work = []
                additions = 0
                for _ in range(cohort):
                    phase += fraction
                    if phase >= 4:
                        first = 7
                        phase -= 4
                    else:
                        first = base
                    for mask, z in ((first, 2), (tail, 1)):
                        contractions, inverse = recipes[mask, z, panel, layout]
                        work.extend(contractions)
                        additions += inverse
                batches.append((work, additions))
        for order, slots in product(protocol['orders'], protocol['cache_slots']):
            recent = {}
            unique = set()
            reference_no = 0
            summaries = []
            full_replay = len(batches) * 2
            for at in range(full_replay):
                work, inverse = batches[at % len(batches)]
                if order == 'grouped':
                    records = {}
                    for contraction in work:
                        records[contraction] = records.get(contraction, 0) + 1
                    requests = records.keys()
                    scratch = max((count for item, count in records.items() if len(item) > 1), default=0)
                else:
                    requests = work
                    scratch = int(any(len(item) > 1 for item in work))
                fillings = 0
                for group in requests:
                    for key in group:
                        reference_no += 1
                        unique.add(key)
                        if key not in recent:
                            fillings += 1
                            if len(recent) == slots:
                                recent.pop(min(recent, key=recent.get))
                        recent[key] = reference_no
                summaries.append((sum(map(len, work)), len(work), inverse, 12 * cohort, scratch, fillings))
            count = len(batches)
            assert summaries[:count] == summaries[count:]
            yield (name, cohort, layout, order, slots), summaries[:count], len(unique)


def expected(case, batches, keys, protocol):
    slots, calls = case['slots'],case['calls']
    epochs = [[0] * 6 for _ in range(len(batches) * calls + 4)]
    for epoch, (issue, raw, inverse, final, scratch, fills) in enumerate(batches * calls):
        epochs[epoch][0] += issue
        epochs[epoch + 1][1] += 2 * issue
        epochs[epoch + 1][5] += 128 * fills
        epochs[epoch + 2][0] += 2 * raw
        epochs[epoch + 3][2] += inverse
        epochs[epoch + 4][0] += 2 * final
        for stage in (epoch, epoch + 1):
            epochs[stage][3] += issue * 256
        for stage, vectors in ((epoch + 1, raw), (epoch + 2, raw), (epoch + 3, final)):
            epochs[stage][4] += vectors * 512
            epochs[stage + 1][4] += vectors * 512
        epochs[epoch + 1][4] += scratch * 512
    arg = max(row[3] for row in epochs) + slots * 32768
    res = max(row[4] for row in epochs)
    fits = arg <= protocol['argument_bytes'] and res <= protocol['result_bytes']
    return dict(distinct=keys, fills=sum(row[-1] for row in batches) * calls,
                max_epoch_fills=max(row[-1] for row in batches), argument_bytes=arg, result_bytes=res,
                fits=fits, base_tokens=sum(max(row[:3]) for row in epochs),
                lower_tokens=sum(max(x + w, y, z) for x, y, z, _, _, w in epochs),
                upper_tokens=sum(max(x + w, y + w, z) for x, y, z, _, _, w in epochs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    settings = json.loads(raw)
    parent = (ROOT / settings['parent']).read_bytes()
    assert sha256(parent).hexdigest() == settings['parent_sha256']
    with zipfile.ZipFile(io.BytesIO(parent)) as archive:
        call = json.loads(archive.read('projection.json'))['call']
    projection = json.loads((args.directory / 'projection.json').read_bytes())
    assert projection['protocol_sha256'] == sha256(raw).hexdigest() and projection['call'] == call
    cases = projection['cases']
    labels = ('mode', 'cohort', 'layout', 'order', 'slots', 'calls')
    actual = {tuple(case[key] for key in labels): case for case in cases}
    assert len(actual) == len(cases)
    verified = 0
    first = None
    for label, batches, keys in audit_schedules(settings, call):
        for calls in settings['calls']:
            row = actual.pop((*label, calls))
            truth = expected(row, batches, keys, settings)
            assert all(row[field] == value for field, value in truth.items()), (label, row, truth)
            verified += 1
            if first is None:
                first = (row, truth)
    assert not actual and verified == len(cases)
    row, truth = first
    controls = ('fills', 'result_bytes', 'upper_tokens')
    for field in controls:
        broken = dict(row, **{field: row[field] + 1})
        assert any(broken[key] != value for key, value in truth.items())
    audit = dict(cases=verified, detected_corruptions=list(controls), all_rows_verified=True)
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Verified {verified} weight-context cases and {len(controls)} corruptions', flush=True)


if __name__ == '__main__':
    main()
