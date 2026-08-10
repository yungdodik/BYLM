

# Fine-tuning one of your own trained models: build the same architecture, load
# the weights you already trained, freeze them, and train only small "adapter"
# layers on top. That is what LoRA is -- the big model stays exactly as it was,
# and only a tiny number of extra numbers learn the new material.
from peft import LoraConfig, get_peft_model

model = GPTDecoder()

_base_ckpt = _mc.get('base_checkpoint')
if _base_ckpt:
    # Loaded BEFORE the adapters go on: checkpoints are saved in plain
    # (already-merged) form, so they must go into the bare model, not the
    # LoRA-wrapped one.
    _ckpt = torch.load(_base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(_ckpt.get('model_state_dict', _ckpt), strict=True)

_lora = _mc.get('lora', {})
model = get_peft_model(model, LoraConfig(
    r=int(_lora.get('r', 8)),
    lora_alpha=int(_lora.get('alpha', 16)),
    lora_dropout=float(_lora.get('dropout', 0.05)),
    target_modules=['c_attn', 'c_proj', 'fc1', 'fc2'],
    bias='none',
    task_type=None,
))
