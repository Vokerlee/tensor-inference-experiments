import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from packet_storage_audit import check_banks, check_sources
from probe_winograd_packet_storage import bank_corpus, source_corpus


def bank_fixture():
    expected = [
        (
            dict(group=0, plane=0, output_start=0),
            np.array([[1, 0, 0], [0, -128, 0]], np.int8),
        ),
        (dict(group=0, plane=1, output_start=0), np.zeros((2, 3), np.int8)),
    ]
    saved = {}
    record = bank_corpus(expected, "bank", saved)
    return expected, record, saved


def test_independent_bank_stream_matches_every_original_code_and_materialization():
    expected, record, raw = bank_fixture()
    assert check_banks(expected, record, raw, array_identity) == 12


@pytest.mark.parametrize(
    "damage", ["count", "format", "writes", "aligned", "directory"]
)
def test_independent_bank_inventory_rejects_modified_metadata(damage):
    expected, record, raw = bank_fixture()
    if damage == "count":
        record["banks"][0]["nonzeros"] += 1
    elif damage == "format":
        record["banks"][0]["selected"] = "csr"
    elif damage == "writes":
        record["expand_into_dense_bank_write_lower_bound_bytes"] = 0
    elif damage == "aligned":
        record["aligned64_sha256"] = "0" * 64
    else:
        record["tight"]["directory_bytes"] += 1
    with pytest.raises(AssertionError):
        check_banks(expected, record, raw, array_identity)


def test_independent_source_verifies_both_packet_formats_and_shared_burst_boundaries():
    values = np.array(
        [
            [[0, 0, 0, 0, 0, 0, 0], [-511, -128, -1, 0, 1, 128, 511]],
            [[0, 1, 2, 3, 4, 5, 6], [508, 0, 0, 0, 0, 0, -508]],
        ],
        np.int32,
    )
    expected = [(0, values)]
    saved = {}
    record = source_corpus(expected, "source", saved)
    assert check_sources(expected, record, saved, array_identity) == values.size
    damaged = copy.deepcopy(record)
    damaged["high_nonzero_values"] += 1
    with pytest.raises(AssertionError):
        check_sources(expected, damaged, saved, array_identity)
