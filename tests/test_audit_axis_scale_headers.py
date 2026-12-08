from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_axis_scale_headers import check_record
from inverse_axis_scale_sharing import shared, select
from probe_inverse_axis_sources import measure


def fixture():
    rng = np.random.default_rng(16)
    values = rng.normal(size=(16, 5, 7)).astype(np.float32)
    values[[0, 1, 5], 0] = 0
    base = shared(values, "coordinate")
    active = np.any(values != 0, -1)
    record = dict(
        source_shape=list(values.shape),
        baseline_steps=base.steps.tolist(),
        source_active=active.tolist(),
        controls={},
    )
    for axis in ("column", "row"):
        proposed = shared(values, axis)
        for ratio in (1.0, 1.5, 2.0, None):
            chosen, decision = select(values, base, proposed, axis=axis, ratio=ratio)
            decision["admitted"] = decision["admitted"].tolist()
            record["controls"][f"{axis}/ratio{ratio or 'unbounded'}"] = dict(
                **measure(
                    values,
                    chosen,
                    base,
                    potential_scales=decision["potential_scale_vectors"],
                ),
                decision=decision,
            )
    return record


def test_independent_current_header_equations():
    assert len(check_record(fixture())) == 8


@pytest.mark.parametrize("field", ["admitted", "steps", "count", "norm"])
def test_corrupt_evidence_is_rejected(field):
    record = deepcopy(fixture())
    chosen = record["controls"]["column/ratio1.5"]
    if field == "admitted":
        chosen["decision"]["admitted"][0][0] ^= True
    elif field == "steps":
        chosen["steps"]["sha256"] = "0" * 64
    elif field == "count":
        chosen["potential_scale_vectors"] += 1
    else:
        chosen["code_l1"][0][0] = -1
    with pytest.raises(ValueError):
        check_record(record)
