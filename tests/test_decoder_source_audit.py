"""Copy-only histories differ from raw consumers and unobserved state."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decoder_source_audit import audit
from meta_source_consumers import trace


class Causal(torch.nn.Conv3d):
    def __init__(self):
        super().__init__(8, 8, 3)

    def forward(self, value, cache=None):
        pad = 2 if cache is None else 0
        if cache is not None:
            value = torch.cat((cache, value), dim=2)
        return super().forward(functional.pad(value, (1, 1, 1, 1, pad, 0)))


class Loop(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.conv = Causal()
        self.mode = mode

    def forward(self, value):
        source = functional.silu(value)
        cache = source[:, :, -2:].clone()
        result = self.conv(source)
        result = self.conv(functional.silu(result), cache)
        if self.mode == 'leaf':
            source.clone()
        if self.mode == 'raw':
            result = result + source
        return result


@torch.inference_mode()
def witness(mode='normal'):
    with torch.device('meta'):
        model = Loop(mode)
        value = torch.empty(1, 8, 3, 4, 4)
        return trace(model, lambda: model(value))


def test_cache_clone_concat_and_padding_close_without_raw_readers():
    summary, rows = audit(witness())
    assert summary['convolution_exclusive_storages'] == 1
    assert summary['fully_observed_copy_path_candidates'] == 2
    assert rows[0]['copy_path_no_arithmetic_barriers']
    assert not rows[0]['copy_path_barriers']


def test_unknown_copy_leaf_is_not_silently_assumed_dead_state():
    summary, rows = audit(witness('leaf'))
    assert summary['copy_path_candidates'] == 2
    assert summary['fully_observed_copy_path_candidates'] == 1
    assert rows[0]['unobserved_copy_leaves']


def test_a_raw_branch_prevents_the_copy_path_classification():
    summary, rows = audit(witness('raw'))
    assert summary['copy_path_candidates'] == 1
    assert not rows[0]['copy_path_no_arithmetic_barriers']


@pytest.mark.parametrize('change', ['summary', 'alias', 'geometry', 'birth', 'padding'])
def test_corrupt_summary_and_graph_contracts_do_not_pass(change):
    record = deepcopy(witness())
    if change == 'summary':
        record['summary']['convolution_exclusive_storages'] += 1
    elif change == 'alias':
        record['events'][0]['alias_only'] = not record['events'][0]['alias_only']
    elif change == 'geometry':
        record['events'][0]['outputs'][0]['elements'] += 1
    elif change == 'birth':
        source = record['summary']['sources'][0]['storage']
        record['storages'][source]['created_event'] = len(record['events'])
    else:
        for event in record['events']:
            if event['operation'] == 'aten.pad.default':
                event['operator_options']['mode'] = 'reflect'
        summary, rows = audit(record)
        assert summary['copy_path_candidates'] == 0
        return
    with pytest.raises(ValueError):
        audit(record)
