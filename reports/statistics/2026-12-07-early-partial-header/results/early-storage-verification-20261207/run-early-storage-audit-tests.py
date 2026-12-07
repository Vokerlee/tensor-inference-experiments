import sys
import pytest
sys.exit(pytest.main(['-q', 'tests/test_early_partial_audit.py', 'tests/test_early_partial_header.py', 'tests/test_early_partial_probe.py', 'tests/test_affine_shared_refinement.py', 'tests/test_endpoint_affine_refinement.py', 'tests/test_header_endpoint_refinement.py', 'tests/test_endpoint_projection_product.py', 'tests/test_audit_ltx_endpoint.py', 'tests/test_fp32_integer_retirement.py', 'tests/test_partial_state_storage.py', 'tests/test_partial_storage_probe.py', 'tests/test_partial_storage_audit.py', 'tests/test_partial_capacity_ledger.py']))
