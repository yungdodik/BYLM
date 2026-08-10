"""
Hyperparameter management for model training.
Provides defaults, validation, and resource estimation.
"""

from typing import Dict, Tuple

from . import estimates

OPTIMIZER_OPTIONS = {
    'adamw': {
        'name': 'AdamW',
        'lr_range': (1e-6, 1e-3),
        'default_lr': 5e-5,
        'description': 'Recommended for most models, decoupled weight decay'
    },
    'adam': {
        'name': 'Adam',
        'lr_range': (1e-6, 1e-3),
        'default_lr': 1e-4,
        'description': 'Classic adaptive optimizer'
    },
    'sgd': {
        'name': 'SGD with Momentum',
        'lr_range': (1e-5, 1e-2),
        'default_lr': 1e-3,
        'description': 'Simple but effective for large models'
    },
    'adagrad': {
        'name': 'Adagrad',
        'lr_range': (1e-6, 1e-3),
        'default_lr': 1e-4,
        'description': 'Good for sparse gradients'
    }
}

SCHEDULER_OPTIONS = {
    'constant': {
        'name': 'Constant',
        'description': 'No learning rate decay'
    },
    'linear': {
        'name': 'Linear',
        'params': ['warmup_steps', 'total_steps'],
        'description': 'Linear decay from initial LR to 0'
    },
    'cosine': {
        'name': 'Cosine',
        'params': ['warmup_steps', 'total_steps', 'num_cycles'],
        'description': 'Cosine annealing with optional restarts'
    },
    'step': {
        'name': 'Step Decay',
        'params': ['step_size', 'gamma'],
        'description': 'Decay LR by gamma every step_size epochs'
    }
}

QUANTIZATION_OPTIONS = {
    'none': {
        'name': 'No Quantization',
        'memory_reduction': '100%',
        'speed_impact': 'Baseline',
        'description': 'Full precision (fp32)'
    },
    '8bit': {
        'name': '8-bit Quantization',
        'memory_reduction': '75%',
        'speed_impact': 'Slight slowdown',
        'description': 'Mixed precision with 8-bit weights'
    },
    '4bit': {
        'name': '4-bit Quantization (QLoRA)',
        'memory_reduction': '87.5%',
        'speed_impact': 'Moderate slowdown',
        'description': 'Ultra-low memory, good for consumer GPUs'
    }
}

PRECISION_OPTIONS = {
    'auto': {
        'name': 'Automatic (recommended)',
        'memory_reduction': 'varies',
        'speed_impact': 'Best for your hardware',
        'description': "Picks 16-bit 'bfloat16' on a graphics card that "
                       "supports it, otherwise full precision — no need "
                       "to know which to choose."
    },
    'fp32': {
        'name': 'Full precision — slowest, most memory',
        'memory_reduction': '0%',
        'speed_impact': 'Baseline',
        'description': "Every number stored with full detail. Safest "
                       "choice, but uses the most memory and is the "
                       "slowest to train."
    },
    'fp16': {
        'name': '16-bit — about half the memory, slightly faster',
        'memory_reduction': '~50%',
        'speed_impact': 'Faster on most GPUs',
        'description': "Stores numbers with less detail to roughly "
                       "halve memory use and speed up training. Works "
                       "on most graphics cards."
    },
    'bf16': {
        'name': "16-bit 'bfloat16' — half the memory, more stable",
        'memory_reduction': '~50%',
        'speed_impact': 'Faster on supporting GPUs',
        'description': "Like 16-bit, but less likely to make training "
                       "unstable. Only available on newer graphics "
                       "cards."
    },
}


def get_precision_options() -> Dict:
    """Return available training-precision options."""
    return PRECISION_OPTIONS


def get_optimizer_options() -> Dict:
    """Return available optimizer configurations."""
    return OPTIMIZER_OPTIONS


def get_scheduler_options() -> Dict:
    """Return available learning rate scheduler configurations."""
    return SCHEDULER_OPTIONS


def get_quantization_options() -> Dict:
    """Return available quantization options."""
    return QUANTIZATION_OPTIONS


def get_default_hyperparameters(model_size: str = 'small',
                               dataset_size: int = 100000) -> Dict:
    """
    Get sensible default hyperparameters based on model and dataset size.

    Args:
        model_size: 'small', 'medium', 'large'
        dataset_size: Number of training samples

    Returns:
        Dictionary of recommended hyperparameters
    """
    presets = {
        'small': {
            'learning_rate': 1e-4,
            'batch_size': estimates.DEFAULT_BATCH_SIZE,
            'num_epochs': estimates.DEFAULT_NUM_EPOCHS,
            # Constant LR + no warm-up by default: a user who types 0.0001
            # should SEE 0.0001, not a scheduler quietly ramping it up from
            # ~0. Warm-up/decay are opt-in via the Advanced scheduler control.
            'warmup_steps': 0,
            'weight_decay': 0.01,
            'gradient_accumulation_steps': 1,
            'max_grad_norm': 1.0,
            'optimizer': 'adamw',
            'scheduler': 'constant',
            'quantization': 'none'
        },
        'medium': {
            'learning_rate': 2e-5,
            'batch_size': 16,
            'num_epochs': 3,
            'warmup_steps': 1000,
            'weight_decay': 0.01,
            'gradient_accumulation_steps': 2,
            'max_grad_norm': 1.0,
            'optimizer': 'adamw',
            'scheduler': 'cosine',
            'quantization': 'none'
        },
        'large': {
            'learning_rate': 1e-5,
            'batch_size': 8,
            'num_epochs': 2,
            'warmup_steps': 2000,
            'weight_decay': 0.01,
            'gradient_accumulation_steps': 4,
            'max_grad_norm': 1.0,
            'optimizer': 'adamw',
            'scheduler': 'cosine',
            'quantization': '4bit'
        }
    }

    base_config = dict(presets.get(model_size, presets['small']))

    # Adjust based on dataset size
    if dataset_size < 10000:
        base_config['num_epochs'] = min(base_config['num_epochs'] * 2, 20)
        base_config['learning_rate'] *= 0.5
    elif dataset_size > 1000000:
        base_config['num_epochs'] = max(1, base_config['num_epochs'] // 2)
        base_config['learning_rate'] *= 1.5

    # Advanced knobs the wizard exposes and defs.py/trainer now honor.
    base_config.setdefault('seed', 42)
    base_config.setdefault('use_validation', True)
    base_config.setdefault('early_stopping', False)
    base_config.setdefault('precision', 'auto')
    base_config.setdefault('gradient_checkpointing', False)

    return base_config


def validate_hyperparameters(hyperparams: Dict,
                             model_config: Dict) -> Tuple[bool, list]:
    """
    Validate hyperparameter choices.

    Returns:
        (is_valid: bool, warnings: list of warning messages)
    """
    warnings = []

    # Validate learning rate
    lr = hyperparams.get('learning_rate', 5e-5)
    if lr < 1e-8 or lr > 1e-1:
        warnings.append(f"Learning rate {lr} is outside typical range (1e-8 to 1e-1)")

    # Validate batch size
    batch_size = hyperparams.get('batch_size', estimates.DEFAULT_BATCH_SIZE)
    if batch_size < 1:
        return False, ["Batch size must be >= 1"]
    if batch_size > 1024:
        warnings.append(f"Batch size {batch_size} is very large, may cause OOM")

    # Validate epochs
    num_epochs = hyperparams.get('num_epochs', estimates.DEFAULT_NUM_EPOCHS)
    if num_epochs < 1:
        return False, ["Number of epochs must be >= 1"]
    if num_epochs > 1000:
        warnings.append(f"Number of epochs {num_epochs} seems excessive")

    # Validate weight decay
    weight_decay = hyperparams.get('weight_decay', 0.01)
    if weight_decay < 0 or weight_decay > 1:
        warnings.append(f"Weight decay {weight_decay} should be between 0 and 1")

    # Validate gradient accumulation
    grad_accum = hyperparams.get('gradient_accumulation_steps', 1)
    if grad_accum < 1:
        return False, ["Gradient accumulation must be >= 1"]
    if grad_accum > 128:
        warnings.append(f"Gradient accumulation {grad_accum} is very high")

    # Validate max grad norm
    max_grad = hyperparams.get('max_grad_norm', 1.0)
    if max_grad <= 0:
        warnings.append("max_grad_norm should be positive")

    # Validate optimizer
    optimizer = hyperparams.get('optimizer', 'adamw')
    if optimizer not in OPTIMIZER_OPTIONS:
        return False, [f"Unknown optimizer: {optimizer}"]

    # Validate scheduler
    scheduler = hyperparams.get('scheduler', 'linear')
    if scheduler not in SCHEDULER_OPTIONS:
        return False, [f"Unknown scheduler: {scheduler}"]

    # Validate quantization
    quantization = hyperparams.get('quantization', 'none')
    if quantization not in QUANTIZATION_OPTIONS:
        return False, [f"Unknown quantization method: {quantization}"]

    # Validate precision
    precision = hyperparams.get('precision', 'auto')
    if precision not in PRECISION_OPTIONS:
        return False, [f"Unknown precision '{precision}' — choose one of "
                       f"{', '.join(PRECISION_OPTIONS)}"]

    return True, warnings

