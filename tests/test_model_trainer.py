"""Tests for ModelTrainer's actual training loop.

Every other test in this suite replaces ModelTrainer with a fake that replays
scripted progress dicts, so until now nothing ever ran a real backward pass.
These do — on a deliberately tiny model so the whole file stays ~1 second on CPU.

Covers the mixed-precision work: autocast/GradScaler must not change fp32
behaviour, gradients must be un-scaled before clipping, and a request for 16-bit
on a machine without a GPU must be downgraded rather than crash the run.
"""
import pytest
import torch
import torch.nn as nn

from backend.model_trainer import ModelTrainer


VOCAB, DIM, SEQ = 50, 32, 8


class TinyLM(nn.Module):
    """Stand-in for the generated GPTDecoder: same call shape, 1000x smaller."""

    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, DIM)
        self.pos_emb = nn.Embedding(SEQ, DIM)
        self.fc1 = nn.Linear(DIM, DIM, bias=False)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)

    def forward(self, input_ids, labels=None):
        h = self.tok_emb(input_ids)
        h = h + self.pos_emb(torch.arange(input_ids.size(1), device=input_ids.device))
        return self.lm_head(torch.relu(self.fc1(h)))


def make_batches(n=4):
    """n identical-shaped batches in the {'input_ids','labels'} form _collate emits."""
    g = torch.Generator().manual_seed(0)
    return [{'input_ids': torch.randint(0, VOCAB, (2, SEQ), generator=g),
             'labels': torch.randint(0, VOCAB, (2, SEQ), generator=g)}
            for _ in range(n)]


def make_trainer(tmp_path, batches=None, **cfg):
    torch.manual_seed(0)
    model = TinyLM()
    batches = batches if batches is not None else make_batches()
    config = {
        'model': model,
        'optimizer': torch.optim.AdamW(model.parameters(), lr=1e-2),
        'loss_fn': nn.CrossEntropyLoss(),
        'train_dataloader': batches,
        'device': 'cpu',
        **cfg,
    }
    trainer = ModelTrainer(str(tmp_path), config)
    trainer.is_setup = True  # skip defs.py loading; objects are supplied directly
    return trainer


# --- the loop actually learns ------------------------------------------------

def test_train_epoch_moves_the_weights_and_returns_a_finite_loss(tmp_path):
    trainer = make_trainer(tmp_path)
    before = trainer.model.fc1.weight.detach().clone()

    loss = trainer.train_epoch(epoch=0)

    assert loss > 0 and torch.isfinite(torch.tensor(loss))
    assert not torch.allclose(before, trainer.model.fc1.weight), \
        "weights did not change — nothing was actually trained"


def test_repeated_epochs_reduce_the_loss(tmp_path):
    """Same 4 batches over and over: the model must be able to memorise them."""
    batches = make_batches(4)
    trainer = make_trainer(tmp_path, batches=batches)

    first = trainer.train_epoch(epoch=0)
    for e in range(1, 12):
        last = trainer.train_epoch(epoch=e)

    assert last < first, f"loss did not fall: {first:.3f} -> {last:.3f}"


def test_empty_dataloader_is_a_clear_error_not_a_silent_zero(tmp_path):
    trainer = make_trainer(tmp_path, batches=[])
    with pytest.raises(ValueError, match="empty"):
        trainer.train_epoch(epoch=0)


# --- gradient accumulation ---------------------------------------------------

def test_gradient_accumulation_steps_the_optimizer_less_often(tmp_path):
    """accum=2 over 4 batches -> 2 optimizer steps, not 4."""
    trainer = make_trainer(tmp_path, gradient_accumulation_steps=2)
    steps = []
    real_step = trainer.optimizer.step
    trainer.optimizer.step = lambda *a, **k: (steps.append(1), real_step(*a, **k))[1]

    trainer.train_epoch(epoch=0)

    assert len(steps) == 2, f"expected 2 optimizer steps, got {len(steps)}"


# --- mixed precision ---------------------------------------------------------

def test_precision_auto_on_cpu_is_full_precision(tmp_path):
    trainer = make_trainer(tmp_path, precision='auto')
    note = trainer._resolve_precision()

    assert trainer._amp_dtype is None, "CPU must train in fp32"
    assert trainer.scaler.is_enabled() is False
    assert note == ''


def test_asking_for_16bit_without_a_gpu_downgrades_with_a_plain_explanation(tmp_path):
    trainer = make_trainer(tmp_path, precision='bf16')
    note = trainer._resolve_precision()

    assert trainer._amp_dtype is None
    assert 'graphics card' in note.lower(), \
        f"downgrade must be explained in plain language, got: {note!r}"


def test_an_unknown_precision_value_falls_back_instead_of_crashing(tmp_path):
    trainer = make_trainer(tmp_path, precision='fp8-turbo')
    note = trainer._resolve_precision()

    assert trainer._amp_dtype is None
    assert 'fp8-turbo' in note


def test_gradients_are_unscaled_before_they_are_clipped(tmp_path):
    """The ordering bug that silently disables gradient clipping under fp16."""
    trainer = make_trainer(tmp_path)
    trainer._resolve_precision()
    calls = []

    real_unscale = trainer.scaler.unscale_
    trainer.scaler.unscale_ = lambda opt: (calls.append('unscale'), real_unscale(opt))[1]

    import backend.model_trainer as mt
    real_clip = mt.torch.nn.utils.clip_grad_norm_
    mt.torch.nn.utils.clip_grad_norm_ = lambda *a, **k: (calls.append('clip'),
                                                        real_clip(*a, **k))[1]
    try:
        trainer.train_epoch(epoch=0)
    finally:
        mt.torch.nn.utils.clip_grad_norm_ = real_clip

    assert calls[:2] == ['unscale', 'clip'], f"wrong order: {calls[:4]}"


def test_evaluate_runs_and_returns_a_finite_loss(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer._resolve_precision()

    assert trainer.evaluate(make_batches(2)) > 0


# --- out-of-memory reporting --------------------------------------------------

class _OOMModel(nn.Module):
    """Stands in for a real model whose forward blows the graphics card's memory."""

    def forward(self, input_ids, labels=None):
        raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")


def test_out_of_memory_error_becomes_a_plain_language_fix_with_the_batch_size(tmp_path):
    trainer = make_trainer(tmp_path, batch_size=32)
    trainer.model = _OOMModel()
    messages = []

    def cb(info):
        if info.get('status') == 'batch_error':
            messages.append(info['message'])

    with pytest.raises(RuntimeError):
        trainer.train_epoch(epoch=0, progress_callback=cb)

    assert messages, "no batch_error progress was reported"
    msg = messages[0]
    assert 'graphics card' in msg.lower()
    assert 'Use less graphics memory (slower training)' in msg
    assert '32' in msg and '16' in msg, f"expected the actual batch size (32 -> 16): {msg!r}"
    assert 'cuda' not in msg.lower(), f"user-facing message must not name CUDA: {msg!r}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_bf16_actually_trains_on_a_gpu(tmp_path):
    trainer = make_trainer(tmp_path, device='cuda', precision='bf16')
    trainer.model = trainer.model.cuda()
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-2)
    before = trainer.model.fc1.weight.detach().clone()

    loss = trainer.train_epoch(epoch=0)

    assert trainer._amp_dtype is torch.bfloat16
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.allclose(before, trainer.model.fc1.weight)
