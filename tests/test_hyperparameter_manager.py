"""
Unit tests for HyperparameterManager.
"""

import pytest
from backend import estimates
from backend import hyperparameter_manager


@pytest.fixture
def hpm():
    return hyperparameter_manager


class TestOptimizerOptions:
    def test_returns_dict(self, hpm):
        opts = hpm.get_optimizer_options()
        assert isinstance(opts, dict)
        assert len(opts) >= 1

    def test_adamw_present(self, hpm):
        opts = hpm.get_optimizer_options()
        assert 'adamw' in opts

    def test_each_optimizer_has_required_keys(self, hpm):
        for key, info in hpm.get_optimizer_options().items():
            assert 'name' in info, f"Optimizer '{key}' missing 'name'"
            assert 'description' in info, f"Optimizer '{key}' missing 'description'"


class TestSchedulerOptions:
    def test_returns_dict(self, hpm):
        opts = hpm.get_scheduler_options()
        assert isinstance(opts, dict)
        assert len(opts) >= 1

    def test_each_scheduler_has_name(self, hpm):
        for key, info in hpm.get_scheduler_options().items():
            assert 'name' in info


class TestGetDefaultHyperparameters:
    def test_returns_dict_with_required_keys(self, hpm):
        defaults = hpm.get_default_hyperparameters('small', 10000)
        for key in ('learning_rate', 'batch_size', 'num_epochs', 'optimizer'):
            assert key in defaults, f"Missing default key: {key}"

    def test_learning_rate_positive(self, hpm):
        defaults = hpm.get_default_hyperparameters('small', 10000)
        assert defaults['learning_rate'] > 0

    def test_batch_size_positive_integer(self, hpm):
        defaults = hpm.get_default_hyperparameters('small', 10000)
        assert isinstance(defaults['batch_size'], int)
        assert defaults['batch_size'] > 0

    def test_gradient_checkpointing_defaults_false(self, hpm):
        defaults = hpm.get_default_hyperparameters('small', 10000)
        assert defaults['gradient_checkpointing'] is False


class TestValidateHyperparameters:
    def test_valid_params_return_bool_and_list(self, hpm):
        params = {
            'learning_rate': 1e-4,
            'batch_size': 16,
            'num_epochs': 3,
            'optimizer': 'adamw',
        }
        is_valid, warnings = hpm.validate_hyperparameters(params, {'d_model': 512})
        assert isinstance(is_valid, bool)
        assert isinstance(warnings, list)

    def test_negative_lr_triggers_warning_or_invalid(self, hpm):
        params = {'learning_rate': -0.1, 'batch_size': 16,
                  'num_epochs': 3, 'optimizer': 'adamw'}
        is_valid, warnings = hpm.validate_hyperparameters(params, {})
        assert not is_valid or len(warnings) > 0

    def test_zero_epochs_triggers_warning_or_invalid(self, hpm):
        params = {'learning_rate': 1e-4, 'batch_size': 16,
                  'num_epochs': 0, 'optimizer': 'adamw'}
        is_valid, warnings = hpm.validate_hyperparameters(params, {})
        assert not is_valid or len(warnings) > 0


class TestEstimateMemoryRequirements:
    def test_returns_dict(self, hpm):
        result = estimates.estimate_memory(
            {'d_model': 512, 'n_layers': 6, 'vocab_size': 30000},
            {'batch_size': 8},
        )
        assert isinstance(result, dict)

    def test_all_numeric_values_non_negative(self, hpm):
        result = estimates.estimate_memory(
            {'d_model': 256, 'n_layers': 4, 'vocab_size': 10000},
            {'batch_size': 4},
        )
        for v in result.values():
            if isinstance(v, (int, float)):
                assert v >= 0


class TestPrecisionOptions:
    def test_returns_all_four(self, hpm):
        opts = hpm.get_precision_options()
        assert set(opts) == {"auto", "fp32", "fp16", "bf16"}

    def test_each_precision_has_name_and_description(self, hpm):
        for key, info in hpm.get_precision_options().items():
            assert info.get("name"), f"Precision '{key}' missing 'name'"
            assert info.get("description"), f"Precision '{key}' missing 'description'"


class TestPrecisionValidation:
    @pytest.mark.parametrize("precision", ["auto", "fp32", "fp16", "bf16"])
    def test_valid_precision_accepted(self, hpm, precision):
        params = {"learning_rate": 1e-4, "batch_size": 16, "num_epochs": 3,
                  "optimizer": "adamw", "precision": precision}
        is_valid, _ = hpm.validate_hyperparameters(params, {})
        assert is_valid

    def test_bad_precision_rejected(self, hpm):
        params = {"learning_rate": 1e-4, "batch_size": 16, "num_epochs": 3,
                  "optimizer": "adamw", "precision": "int8"}
        is_valid, warnings = hpm.validate_hyperparameters(params, {})
        assert not is_valid
        assert any("precision" in w.lower() for w in warnings)

    def test_missing_precision_defaults_to_auto_and_is_valid(self, hpm):
        params = {"learning_rate": 1e-4, "batch_size": 16, "num_epochs": 3,
                  "optimizer": "adamw"}
        is_valid, _ = hpm.validate_hyperparameters(params, {})
        assert is_valid


def test_fp16_memory_estimate_lower_than_fp32():
    """fp16/bf16 halve stored weights + activations, so the total estimate
    (and its GB components) must come in below fp32 for the same model."""
    arch = {"vocab_size": 30000, "n_layers": 12, "d_model": 768,
            "n_heads": 12, "context_window": 1024}
    fp32 = estimates.estimate_memory(
        arch, {"batch_size": 8, "optimizer": "adamw", "precision": "fp32"})
    fp16 = estimates.estimate_memory(
        arch, {"batch_size": 8, "optimizer": "adamw", "precision": "fp16"})
    assert fp16["total_gb"] < fp32["total_gb"]
    assert fp16["model_weights_gb"] < fp32["model_weights_gb"]
    assert fp16["activations_gb"] < fp32["activations_gb"]


def test_lora_fine_tuning_needs_far_less_memory_than_full_training():
    """Frozen weights get no gradient and no optimizer state.

    Pricing every parameter as trainable overstates a LoRA run several times
    over — enough to tell a user their card can't do a job it does easily.
    """
    arch = {"vocab_size": 50257, "n_layers": 36, "d_model": 1280,
            "n_heads": 20, "context_window": 1024}
    hp = {"batch_size": 4, "optimizer": "adamw", "precision": "fp32"}

    full = estimates.estimate_memory(arch, hp)
    lora = estimates.estimate_memory(
        dict(arch, base_source="hf", lora={"enabled": True, "r": 8}), hp)

    assert lora["gradients_gb"] < full["gradients_gb"] / 10
    assert lora["optimizer_states_gb"] < full["optimizer_states_gb"] / 10
    assert lora["total_gb"] < full["total_gb"]
    # the frozen weights are still resident — LoRA doesn't make them vanish
    assert lora["model_weights_gb"] == full["model_weights_gb"]


def test_memory_estimate_derives_params_from_architecture():
    """model_config as saved by the wizard has no 'num_params' key, so the
    estimate used to come out 0.0 GB for every real project."""
    arch = {"vocab_size": 30000, "n_layers": 12, "d_model": 768,
            "n_heads": 12, "context_window": 1024}
    est = estimates.estimate_memory(arch, {"batch_size": 8,
                                                  "optimizer": "adamw"})
    assert est["recommended_gpu_vram_gb"] > 0.5, est
    assert est["model_weights_gb"] > 0
