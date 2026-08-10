"""Hardware capability probing for training precision.

No Qt imports — this is pure backend, called off the UI thread because
torch.cuda.* calls here can initialise a CUDA context (slow, ~1-2s).
"""

import functools


@functools.lru_cache(maxsize=1)
def probe() -> dict:
    """Detect what this machine can actually run. Never raises.

    Returns a dict with plain-language `reason` explaining any missing
    capability, empty string when everything works.
    """
    result = {
        'cuda': False, 'gpu_name': '', 'vram_gb': 0.0,
        'bf16': False, 'bitsandbytes': False, 'reason': '',
    }

    try:
        import torch
    except Exception:
        result['reason'] = ("PyTorch isn't available — training precision "
                             "options can't be checked, so full precision "
                             "(fp32) will be used.")
        return result

    try:
        result['cuda'] = bool(torch.cuda.is_available())
    except Exception:
        result['cuda'] = False

    if not result['cuda']:
        result['reason'] = ("No graphics card detected — training will use "
                             "your processor, which is slower.")
        return result

    try:
        result['gpu_name'] = torch.cuda.get_device_properties(0).name
    except Exception:
        pass

    try:
        result['vram_gb'] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    except Exception:
        pass

    try:
        result['bf16'] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        result['bf16'] = False

    if not result['bf16']:
        result['reason'] = ("Your graphics card is older, so 16-bit "
                             "'bfloat16' isn't available; 'fp16' will still "
                             "save memory.")

    try:
        import bitsandbytes  # noqa: F401
        result['bitsandbytes'] = True
    except Exception:
        result['bitsandbytes'] = False
        if not result['reason']:
            result['reason'] = ("The 4-bit/8-bit memory saver isn't installed on "
                                 "this machine, so those options are unavailable. "
                                 "Everything else works normally.")

    return result
