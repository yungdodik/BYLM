"""
Regression tests for hyperparameter fixes ported from the cross-check audit:
- #13 optimizer key spelling (adgrad -> adagrad)
- #12 memory estimate reports total_gb (not total_mb among *_gb keys)
"""

from backend import estimates
from backend import hyperparameter_manager as hm


def test_adagrad_key_present_and_validates():
    opts = hm.get_optimizer_options()
    assert "adagrad" in opts
    assert "adgrad" not in opts
    result = hm.validate_hyperparameters({"optimizer": "adagrad"}, {})
    assert result[0] is True


def test_memory_estimate_reports_total_gb():
    est = estimates.estimate_memory({"num_params": 1_000_000}, {"batch_size": 8})
    assert "total_gb" in est
    assert "total_mb" not in est
