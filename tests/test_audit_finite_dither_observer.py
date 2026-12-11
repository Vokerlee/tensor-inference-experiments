"""Independent stages must reject corrupted retained scientific evidence."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_finite_dither_observer import audit_native, audit_scalar, audit_tiny
from probe_finite_dither_observer import QUOTIENTS, native_fixture, scalar_cells, tiny_joint


def test_scalar_replayer_checks_valid_table_and_rejects_one_wrong_cell():
    codes, _ = scalar_cells()
    record = dict(scalar_quotients=list(QUOTIENTS))
    assert audit_scalar(dict(scalar_codes=codes), record)[0] == 393216
    codes[0, 0, 0] += 1
    with pytest.raises(AssertionError):
        audit_scalar(dict(scalar_codes=codes), record)


def test_joint_replayer_checks_exact_answers_and_rejects_changed_error():
    recon, errors, energy, records = tiny_joint()
    a = dict(tiny_reconstruction_half_units=recon, tiny_error_half_units=errors,
             tiny_energy_quarter_units=energy)
    moments = audit_tiny(a, dict(tiny_cases=records))
    assert moments[0]['mean'] == ['175', '4']
    assert moments[1]['second'] == ['1297', '16']
    errors[0, 0, 0] += 1
    with pytest.raises(AssertionError):
        audit_tiny(a, dict(tiny_cases=records))


def test_native_replayer_rejects_one_changed_fp32_output_word():
    a, record = native_fixture()
    words, error = audit_native(a, dict(native=record))
    assert words == 574 and error > 0
    a['native_frame'][0, 0] = np.nextafter(a['native_frame'][0, 0], np.float32(np.inf))
    with pytest.raises(AssertionError):
        audit_native(a, dict(native=record))
