import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from layer_progress_journal import LayerJournal, recover


def start(tmp_path):
    report, path = tmp_path / "report.json", tmp_path / "in-progress-layers.log"
    report.write_text(json.dumps(dict(status="running", mode="trial")))
    return (
        report,
        path,
        LayerJournal(path, report, mode="trial", layers=["conv1", "conv2"]),
    )


def test_interrupted_case_preserves_actual_nested_layer_records_without_full_rewrite(
    tmp_path,
):
    report, path, journal = start(tmp_path)
    original = report.read_bytes()
    row = dict(
        layer="conv1",
        work=dict(issued_vectors=12),
        source_batches=[dict(sha256="abcd")],
    )
    journal.append(row)
    recovered = recover(path, report)
    assert recovered.mode == "trial" and recovered.layers == (row,)
    assert recovered.incomplete_tail_bytes == 0
    assert report.read_bytes() == original
    assert journal.statistics == dict(
        completed_layer_records=1, logical_journal_bytes=path.stat().st_size
    )


def test_torn_final_record_is_reported_and_left_unchanged(tmp_path):
    report, path, journal = start(tmp_path)
    row = dict(layer="conv1", work=dict(a=1))
    journal.append(row)
    tail = b'{"layer":"conv2","work":'
    with path.open("ab") as stream:
        stream.write(tail)
    saved = path.read_bytes()
    recovered = recover(path, report)
    assert recovered.layers == (row,) and recovered.incomplete_tail_bytes == len(tail)
    assert path.read_bytes() == saved


def test_a_changed_report_cannot_be_used_as_the_journal_base(tmp_path):
    report, path, journal = start(tmp_path)
    journal.append(dict(layer="conv1"))
    report.write_text('{"status":"changed"}')
    with pytest.raises(ValueError, match="unchanged"):
        recover(path, report)


def test_retirement_requires_all_layers_and_a_new_full_checkpoint(tmp_path):
    report, path, journal = start(tmp_path)
    journal.append(dict(layer="conv1"))
    with pytest.raises(ValueError, match="partial"):
        journal.retire()
    assert path.exists()
    journal.append(dict(layer="conv2"))
    with pytest.raises(ValueError, match="complete-case"):
        journal.retire()
    report.write_text(
        json.dumps(
            dict(status="complete", layers=[dict(layer="conv1"), dict(layer="conv2")])
        )
    )
    journal.retire()
    assert not path.exists()


@pytest.mark.parametrize("name", ["conv2", "unknown"])
def test_out_of_order_record_is_rejected_before_any_write(tmp_path, name):
    _, path, journal = start(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="declared order"):
        journal.append(dict(layer=name))
    assert path.read_bytes() == before


def test_existing_journal_is_not_overwritten(tmp_path):
    report, path, _ = start(tmp_path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        LayerJournal(path, report, mode="other", layers=["conv1"])
    assert path.read_bytes() == before


def test_nonfinite_layer_data_is_rejected_without_damaging_prior_evidence(tmp_path):
    _, path, journal = start(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        journal.append(dict(layer="conv1", error=float("nan")))
    assert path.read_bytes() == before


def test_duplicate_layer_in_saved_journal_is_rejected(tmp_path):
    report, path, journal = start(tmp_path)
    journal.append(dict(layer="conv1"))
    with path.open("ab") as stream:
        stream.write(b'{"layer":"conv1"}\n')
    with pytest.raises(ValueError, match="order differs"):
        recover(path, report)
