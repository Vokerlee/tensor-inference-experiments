"""Raw branches, alias views and mutations must prevent unsafe replacement."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from meta_source_consumers import SourceConsumers, trace


class Branch(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.conv = torch.nn.Conv2d(8, 8, 3, padding=1)
        self.mode = mode

    def forward(self, value):
        source = torch.nn.functional.silu(value)
        if self.mode == 'mutation':
            source.add_(1)
        result = self.conv(source.view_as(source))
        if self.mode == 'raw':
            return result + source
        if self.mode == 'output':
            return result, source
        return result


@pytest.mark.parametrize('mode,exclusive', [('exclusive', True), ('raw', False), ('output', False), ('mutation', False)])
def test_storage_contract_distinguishes_alias_only_from_real_reads(mode, exclusive):
    with torch.device('meta'):
        model = Branch(mode)
        value = torch.empty(1, 8, 4, 4)
        result = trace(model, lambda: model(value))
    source = result['summary']['sources'][0]
    assert source['convolution_exclusive_producer_storage'] == exclusive
    assert source['producer_operation'] == 'aten.silu.default'
    assert result['summary']['candidate_calls'] == 1
    assert any(event['alias_only'] for event in result['events'])


def test_real_tensors_are_rejected_before_holding_their_storage():
    recorder = SourceConsumers()
    with pytest.raises(ValueError, match='meta tensors'):
        recorder.tensor(torch.ones(1))
    assert not recorder.storages


def test_copy_geometry_and_padding_literals_are_retained_without_tensor_values():
    recorder = SourceConsumers()
    with torch.device('meta'), recorder:
        value = torch.empty(1, 8, 2, 4, 4)
        value = torch.nn.functional.pad(value, (1, 1, 1, 1, 0, 0), value=0)
        torch.cat((value, value), dim=2)
    pad = next(event for event in recorder.events if event['operation'] in ('aten.pad.default', 'aten.constant_pad_nd.default'))
    concat = next(event for event in recorder.events if event['operation'] == 'aten.cat.default')
    assert pad['operator_options']['pad'] == [1, 1, 1, 1, 0, 0]
    assert pad['operator_options'].get('mode', 'constant') == 'constant' and pad['operator_options']['value'] == 0
    assert concat['operator_options'] == {'dim': 2}
