"""Arbitrary row/quad masks versus independent row-gathered dense instructions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance
from probe_sparse_embedding import execute
from sparse_embedding_cases import PATTERNS, base_cases, output_matrix, pack_case, pack_general


ROOT = Path(__file__).resolve().parents[1]


def row_fixtures():
    rng = np.random.default_rng(247031)
    words, records, cases = [], [], []
    # Existing base matrices supply integer, carry, cancellation and exponent
    # controls. The new physical B and each row's mask are independently chosen.
    selected_bases = [row for row in base_cases() if row[0]['kind'] != 'cancellation']
    selected_bases = selected_bases[:7] + selected_bases[-12:]
    for metadata, a, _, c in selected_bases:
        patterns = np.asarray(PATTERNS)[rng.integers(0, 6, (16, 4))]
        if metadata['kind'] == 'integer_layout':
            physical_b = rng.integers(-4, 5, (16, 8)).astype(np.float16)
        else:
            raw = (rng.integers(0, 2, (16, 8), dtype=np.uint16) << 15
                   | rng.integers(1, 30, (16, 8), dtype=np.uint16) << 10
                   | rng.integers(0, 1024, (16, 8), dtype=np.uint16))
            physical_b = raw.view(np.float16)
        expanded_a = np.zeros((16, 16), dtype=np.float16)
        for row in range(16):
            selected = np.asarray([4 * quad + int(position) for quad in range(4) for position in patterns[row, quad]])
            expanded_a[row, selected] = a[row]
        original = len(words)
        words.append(pack_general(a, np.zeros((8, 8), dtype=np.float16), c,
                                  expanded_a, physical_b, patterns))
        records.append(dict(kind='original', case=len(cases), **{key: value for key, value in metadata.items() if key != 'kind'}))
        oracle_indices = []
        for row in range(16):
            selected = np.asarray([4 * quad + int(position) for quad in range(4) for position in patterns[row, quad]])
            selected_b = physical_b[selected]
            oracle_indices.append(len(words))
            words.append(pack_case(np.broadcast_to(a[row], (16, 8)).copy(), selected_b,
                                   np.broadcast_to(c[row], (16, 8)).copy(), (0, 1), 0.))
            records.append(dict(kind='row_oracle', case=len(cases), row=row))
        cases.append(dict(original=original, row_oracles=oracle_indices, patterns=patterns.tolist(),
                          base=metadata))
    return np.stack(words), records, cases


def run(destination):
    destination.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, ('probe_row_sparse_embedding.py', 'sparse_embedding_cases.py',
                                        'probe_sparse_embedding.py', 'sparse_embedding_probe.cu.in',
                                        'probe_carry_instructions.py', 'experiment_evidence.py', 'array_evidence_audit.py'))
    words, records, cases = row_fixtures()
    np.savez_compressed(destination / 'inputs.npz', words=words)
    report = dict(status='running', records=records, cases=cases, **provenance,
                  scope='row-dependent 2:4 support, native row-gathered compact oracle; no mathematical-model proof or timing/energy claim')
    try:
        outputs = execute(words, destination, report)
        np.savez_compressed(destination / 'outputs.npz', outputs=outputs)
        mismatches, expanded_mismatches = 0, 0
        for case in cases:
            actual = output_matrix(outputs[case['original'], 2])
            expanded = output_matrix(outputs[case['original'], 1])
            expected = np.stack([output_matrix(outputs[index, 0])[0] for index in case['row_oracles']])
            case['different_words'] = int(np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32)))
            mismatches += case['different_words']
            expanded_mismatches += int(np.count_nonzero(actual.view(np.uint32) != expanded.view(np.uint32)))
        report.update(status='complete', compared_sparse_words=128 * len(cases),
                      compact_row_oracle_different_words=mismatches,
                      expanded_different_words=expanded_mismatches)
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        for name in ('inputs.npz', 'outputs.npz', 'probe.ptx'):
            if (destination / name).exists():
                report[name + '_sha256'] = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'device', 'compared_sparse_words',
                                                 'compact_row_oracle_different_words', 'expanded_different_words')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    run(parser.parse_args().destination.resolve())
