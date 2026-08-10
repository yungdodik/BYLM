"""Resuming a LoRA run ("Train more" / "Retrain") must restore the ADAPTERS,
not push the checkpoint's merged plain weights back into the rebuilt model.

Under the 4-bit/8-bit memory saver the rebuilt model's frozen layers are
packed bytes, so loading merged (ordinary) weights into them raised a size
mismatch on every layer (`torch.Size([401408, 1])`). The fix: save the
adapters separately (`checkpoint['adapter_state_dict']`) and restore THOSE on
resume -- the frozen base is already correct straight out of the rebuilt
defs.py (from the HF snapshot or from base_checkpoint), so the merged weights
were never actually needed to continue training. See
ModelTrainer._adapter_state_dict / _load_adapter_state_dict / save_checkpoint
/ load_checkpoint in backend/model_trainer.py.

peft initialises lora_B to ZERO, so an adapter that never got a deliberate
training delta is a mathematical no-op -- "restored" and "discarded" would be
indistinguishable. Every model below goes through trained_lora_model() (from
test_lora.py) to seed a real, non-zero delta first -- the same trap that
burned this project once already (docs/changelog.md v0.15.3-alpha).
"""
import pytest
import torch

from tests.test_lora import MiniDecoder, VOCAB, SEQ, wrap, trained_lora_model, make_trainer


# --- the real contract ---------------------------------------------------

def test_adapters_survive_save_and_resume_round_trip(tmp_path):
    """Save a trained LoRA run, resume into a FRESH model/trainer (as
    "Train more" does), and check both the tensors and the forward pass.
    """
    m = trained_lora_model()
    m.eval()
    x = torch.randint(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        expected = m(input_ids=x)

    trainer = make_trainer(tmp_path, m)
    trainer.save_checkpoint(epoch=0, step=1, loss=1.0)

    # A fresh trainer + freshly-wrapped model, exactly what rebuilding from
    # defs.py gives you: same frozen base (defs.py is deterministic), adapters
    # back at their untrained (zero) init. Same seed as trained_lora_model()
    # used before it perturbed lora_B, so the base weights line up.
    torch.manual_seed(0)
    fresh = wrap(MiniDecoder())
    resumed = make_trainer(tmp_path, fresh)
    resumed.load_checkpoint(str(tmp_path / 'checkpoints' / '0.pth'))

    trained_adapters = {k: v for k, v in m.state_dict().items() if '.lora_' in k}
    resumed_adapters = {k: v for k, v in fresh.state_dict().items() if '.lora_' in k}
    for k, v in trained_adapters.items():
        assert torch.allclose(v, resumed_adapters[k], atol=1e-6), \
            f"adapter {k} was not restored on resume"

    fresh.eval()
    with torch.no_grad():
        got = fresh(input_ids=x)
    assert torch.allclose(expected, got, atol=1e-5), (
        f"resumed model doesn't match the trained one (max diff "
        f"{(expected - got).abs().max():.2e}) -- the fine-tune was discarded "
        f"on resume")


# --- what gets written to disk --------------------------------------------

def test_lora_checkpoint_carries_adapter_state_dict(tmp_path):
    m = trained_lora_model()
    trainer = make_trainer(tmp_path, m)
    trainer.save_checkpoint(epoch=0, step=1, loss=1.0)

    ckpt = torch.load(tmp_path / 'checkpoints' / '0.pth', weights_only=False)
    assert ckpt.get('adapter_state_dict'), \
        "a LoRA run's checkpoint must carry adapter_state_dict"
    assert all('.lora_' in k for k in ckpt['adapter_state_dict'])


def test_plain_run_checkpoint_has_no_adapter_state_dict(tmp_path):
    """A from-scratch run trains no adapters, so there is nothing to save."""
    m = MiniDecoder()
    trainer = make_trainer(tmp_path, m)
    trainer.save_checkpoint(epoch=0, step=1, loss=1.0)

    ckpt = torch.load(tmp_path / 'checkpoints' / '0.pth', weights_only=False)
    assert not ckpt.get('adapter_state_dict')


# --- old checkpoints from before this fix ---------------------------------

def test_pre_fix_checkpoint_raises_plain_language_error(tmp_path):
    """A checkpoint saved before this fix has model_state_dict (merged plain
    weights) but no adapter_state_dict. Loading it into a LoRA model must
    fail with the plain-language "older version" error, not a raw torch
    key-mismatch/size-mismatch exception.

    On CPU the merged weights are ordinary shapes, so loading them back into
    an (unquantized) LoRA model's base actually succeeds -- the failure this
    fix guards against only happens when the rebuilt model's frozen layers
    are packed bytes (the 4-bit/8-bit memory saver, CUDA-only). Reproduce
    that same signature -- a size mismatch on a base weight, e.g. the
    reported `torch.Size([401408, 1])` -- without needing a GPU, by
    corrupting one tensor's shape in the "old" checkpoint.
    """
    m = trained_lora_model()
    trainer = make_trainer(tmp_path, m)
    model_state = trainer._plain_state_dict()
    model_state['tok_emb.weight'] = model_state['tok_emb.weight'].reshape(-1, 1)
    old_style_checkpoint = {
        'epoch': 0,
        'global_step': 1,
        'model_state_dict': model_state,
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'loss': 1.0,
        'losses': [],
        'val_losses': [],
        'config': trainer.config,
        'timestamp': '2020-01-01T00:00:00',
    }
    ckpt_path = tmp_path / 'checkpoints' / 'old.pth'
    torch.save(old_style_checkpoint, ckpt_path)

    fresh = wrap(MiniDecoder())
    resumed = make_trainer(tmp_path, fresh)
    with pytest.raises(RuntimeError, match='older version'):
        resumed.load_checkpoint(str(ckpt_path))


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
