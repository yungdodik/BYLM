"""
Unit tests for backend.estimates — the single shared math module behind
ArchitectureBuilder and HyperparameterManager (pure functions, no Qt/torch/disk).
"""

from backend import estimates

TINY = {'vocab_size': 1000, 'n_layers': 2, 'd_model': 64,
        'n_heads': 4, 'context_window': 32}


def test_estimate_parameters_positive():
    assert isinstance(estimates.estimate_parameters(TINY), int)
    assert estimates.estimate_parameters(TINY) > 0
    assert estimates.estimate_parameters(BIG) > estimates.estimate_parameters(TINY)


def test_estimate_model_size_has_no_memory_key():
    """memory_gb was dead (no caller read it) and has been dropped."""
    est = estimates.estimate_model_size(TINY)
    assert set(est) == {'num_params', 'num_params_millions'}


def test_estimate_memory_derives_params_when_missing():
    est = estimates.estimate_memory({'d_model': 768, 'n_layers': 12,
                                     'n_heads': 12, 'vocab_size': 30000},
                                    {'batch_size': 8})
    assert est['model_weights_gb'] > 0
    assert est['recommended_gpu_vram_gb'] > 0


def test_estimate_memory_honors_explicit_num_params():
    est = estimates.estimate_memory({'num_params': 1_000_000}, {'batch_size': 8})
    assert est['total_gb'] > 0


def test_there_is_no_training_time_estimate():
    """Deleted in v0.22.6: it assumed 100 samples/sec on every machine. If it
    ever comes back it must measure real throughput, not guess."""
    assert not hasattr(estimates, 'estimate_training_time')


def test_format_param_count_millions_and_billions():
    assert estimates.format_param_count(TINY).endswith('M')
    big = estimates.format_param_count(
        {'vocab_size': 50000, 'n_layers': 48, 'd_model': 4096,
         'context_window': 2048})
    assert big.endswith('B')


def test_check_dataset_compatibility_statuses():
    assert estimates.check_dataset_compatibility(1000, 0)['status'] == 'unknown'
    assert estimates.check_dataset_compatibility(1000, 30000)['status'] == 'ok'
    assert estimates.check_dataset_compatibility(1000, 500)['status'] == 'overfit'


BIG = {'vocab_size': 30000, 'n_layers': 12, 'd_model': 768,
       'n_heads': 12, 'context_window': 1024}


def test_gradient_checkpointing_lowers_memory_estimate():
    """Checkpointing trades compute for memory: activations (and so total
    VRAM) should estimate LOWER with the flag on than off, same config."""
    off = estimates.estimate_memory(BIG, {'batch_size': 8, 'gradient_checkpointing': False})
    on = estimates.estimate_memory(BIG, {'batch_size': 8, 'gradient_checkpointing': True})
    assert on['activations_gb'] < off['activations_gb']
    assert on['total_gb'] < off['total_gb']


def test_gradient_checkpointing_absent_matches_explicit_false():
    """No caller has to pass the flag for old behaviour: missing key and
    key=False must produce identical estimates."""
    absent_mem = estimates.estimate_memory(BIG, {'batch_size': 8})
    off_mem = estimates.estimate_memory(BIG, {'batch_size': 8, 'gradient_checkpointing': False})
    assert absent_mem == off_mem


if __name__ == '__main__':
    test_estimate_parameters_positive()
    test_estimate_model_size_has_no_memory_key()
    test_estimate_memory_derives_params_when_missing()
    test_estimate_memory_honors_explicit_num_params()
    test_there_is_no_training_time_estimate()
    test_format_param_count_millions_and_billions()
    test_check_dataset_compatibility_statuses()
    test_gradient_checkpointing_lowers_memory_estimate()
    test_gradient_checkpointing_absent_matches_explicit_false()
    print("ok")
