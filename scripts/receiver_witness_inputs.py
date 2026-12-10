"""Read prespecified existing receivers from three families, without inference."""

from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import complete_report
from frozen_affine9_sources import sana_sources
from pinned_receiver_inputs import ReceiverInputs


ROOT = Path(__file__).resolve().parents[1]


def selected_rows(values):
    values = values.reshape(-1, values.shape[-1])
    indices = np.linspace(0, len(values) - 1, min(128, len(values)), dtype=np.int64)
    assert len(indices) == len(np.unique(indices))
    return values[indices], indices


def cases():
    for directory in ('spatial-native224-20261204', 'full-row-native-20261204'):
        folder = ROOT / 'results' / directory
        report = complete_report(folder)
        assert len(report['calls']) == 1 and report['native_repeat_matches_bytes']
        call = report['calls'][0]
        path = ROOT / call['arrays']
        assert digest(path) == call['arrays_sha256']
        with np.load(path, allow_pickle=False) as archive:
            source, indices = selected_rows(archive['source'])
            weight = archive['weight_kn'].T.copy()
        assert weight.shape == (128, source.shape[1])
        yield dict(network='convnextv2', case=directory, layer=call['layer'],
                   input_archive=str(path.relative_to(ROOT)), input_sha256=digest(path),
                   selected_rows=indices.tolist(), baseline_cast='FP32 native source -> BF16'), source, weight

    capture = ROOT / 'results/sana-projection-capture-20261202'
    parent = complete_report(capture)
    weights = {record['block']: record for record in parent['weights']}
    for tags, values, previous in sana_sources(
        ROOT, capture, ROOT / 'results/fused-center-sana-receivers-20261208/report.json'
    ):
        if tags['block'] not in (0, 14, 27):
            continue
        record = weights[tags['block']]
        path = capture / record['arrays']
        assert digest(path) == record['arrays_sha256']
        with np.load(path, allow_pickle=False) as archive:
            weight = archive['weight']
        assert array_identity(weight) == record['weight_identity']
        assert weight.ndim == 2 and weight.shape[1] == values.shape[1] and weight.shape[0] >= 128
        values, indices = selected_rows(values)
        yield dict(**tags, selected_rows=indices.tolist(), weight_archive=str(path.relative_to(ROOT)),
                   weight_archive_sha256=record['arrays_sha256'], baseline_cast='already captured BF16'), values, weight[:128].copy()

    reader = ReceiverInputs(
        ROOT, ROOT / 'results/high-fifo-real-receiver-20261207/report.json',
        ROOT / 'results/ltx-portable-native-projections-v2-20261202'
    )
    for values, weights, bias, record in reader.cases():
        source, indices = selected_rows(values)
        assert weights.shape == (128, source.shape[1])
        yield dict(network='ltx', block=record['block'], step=record['step'], operation=record['operation'],
                   source_archive_sha256=record['source_archive_sha256'], selected_rows=indices.tolist(),
                   parameters=reader.selected_parameters[-1], baseline_cast='already captured BF16'), source, weights
