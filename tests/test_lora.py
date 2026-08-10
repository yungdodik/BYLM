"""The LoRA merge contract.

A LoRA run trains small adapters bolted onto frozen weights. Its raw state_dict
is full of `lora_A`/`lora_B`/`base_layer` keys that an ordinary model cannot
load. ModelTrainer._plain_state_dict folds the adapters back in so that every
checkpoint BYLM writes has the SAME shape, whether or not LoRA was used.

That is the single assumption Inference, Export and text_generator all rest on.
If these tests fail, a LoRA-trained project will either refuse to load or --
much worse -- load a random model and emit gibberish. Do not weaken them to
`strict=False`; that is exactly the failure mode they exist to catch.
"""
import pytest
import torch
import torch.nn as nn

from backend.model_trainer import ModelTrainer

peft = pytest.importorskip("peft", reason="peft is required for LoRA fine-tuning")


VOCAB, DIM, SEQ = 40, 32, 8


class MiniDecoder(nn.Module):
    """Same submodule names as the generated GPTDecoder, including weight tying."""

    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, DIM)
        self.c_attn = nn.Linear(DIM, 3 * DIM, bias=False)
        self.c_proj = nn.Linear(DIM, DIM, bias=False)
        self.fc1 = nn.Linear(DIM, 4 * DIM, bias=False)
        self.fc2 = nn.Linear(4 * DIM, DIM, bias=False)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying, as in defs.py

    def forward(self, input_ids, labels=None):
        h = self.tok_emb(input_ids)
        h = h + self.c_proj(self.c_attn(h)[..., :DIM])
        h = h + self.fc2(torch.relu(self.fc1(h)))
        return self.lm_head(h)


def wrap(model, r=8):
    return peft.get_peft_model(model, peft.LoraConfig(
        r=r, lora_alpha=16, lora_dropout=0.0,
        target_modules=['c_attn', 'c_proj', 'fc1', 'fc2'],
        bias='none', task_type=None,
    ))


def trained_lora_model():
    """A LoRA model whose adapters are NON-trivial (untrained lora_B is all zeros)."""
    torch.manual_seed(0)
    m = wrap(MiniDecoder())
    with torch.no_grad():
        for name, p in m.named_parameters():
            if 'lora_B' in name:
                p.add_(torch.randn_like(p) * 0.05)
    return m


def make_trainer(tmp_path, model):
    return ModelTrainer(str(tmp_path), {
        'model': model,
        'optimizer': torch.optim.AdamW([p for p in model.parameters()
                                        if p.requires_grad], lr=1e-3),
        'device': 'cpu',
    })


# --- peft works on our hand-written model at all ------------------------------

def test_peft_wraps_the_plain_module_and_keeps_weight_tying():
    m = wrap(MiniDecoder())
    base = m.get_base_model()

    assert base.lm_head.weight is base.tok_emb.weight, "weight tying was broken"
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all('lora_' in n for n in trainable), \
        f"only adapters may train, got: {trainable[:3]}"


def test_the_frozen_base_is_a_tiny_fraction_of_trainable_parameters():
    # r=2 on a toy model: at r=8 the adapters are a third of a 32-dim layer,
    # which says nothing about the real thing (d_model 512+, where r=8 is ~1%).
    m = wrap(MiniDecoder(), r=2)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())

    assert trainable < total * 0.2, f"{trainable}/{total} trainable — adapters too big"


def test_lora_forward_returns_raw_logits_not_a_wrapper_object():
    """The trainer does logits.view(...); anything but a Tensor crashes it."""
    m = wrap(MiniDecoder())
    out = m(input_ids=torch.randint(0, VOCAB, (2, SEQ)))

    assert isinstance(out, torch.Tensor), f"expected Tensor, got {type(out).__name__}"
    assert out.shape == (2, SEQ, VOCAB)


# --- the contract itself ------------------------------------------------------

def test_merged_checkpoint_loads_into_a_plain_model_strictly(tmp_path):
    """A LoRA checkpoint must load into an ordinary model with NO key mismatch."""
    m = trained_lora_model()
    sd = make_trainer(tmp_path, m)._plain_state_dict()

    assert not [k for k in sd if 'lora_' in k or 'base_layer' in k], \
        "adapter keys leaked into the checkpoint"

    fresh = MiniDecoder()
    fresh.load_state_dict(sd, strict=True)  # must not raise


def test_the_merged_model_actually_computes_the_same_thing(tmp_path):
    """Not just loadable — numerically the model the user trained."""
    m = trained_lora_model()
    m.eval()
    x = torch.randint(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        expected = m(input_ids=x)

    fresh = MiniDecoder()
    fresh.load_state_dict(make_trainer(tmp_path, m)._plain_state_dict(), strict=True)
    fresh.eval()
    with torch.no_grad():
        got = fresh(input_ids=x)

    assert torch.allclose(expected, got, atol=1e-5), \
        f"merged model differs, max diff {(expected - got).abs().max():.2e}"


def test_saving_leaves_the_training_model_untouched(tmp_path):
    """The fold must be undone: training continues, adapters still trainable."""
    m = trained_lora_model()
    m.eval()
    x = torch.randint(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        before = m(input_ids=x)

    trainer = make_trainer(tmp_path, m)
    trainer._plain_state_dict()

    with torch.no_grad():
        after = m(input_ids=x)
    assert torch.allclose(before, after, atol=1e-6), "model was left merged"
    assert any(p.requires_grad for p in m.parameters()), "adapters stopped training"


def test_a_non_lora_model_is_saved_unchanged(tmp_path):
    """The plain path must stay byte-identical to what it always was."""
    m = MiniDecoder()
    sd = make_trainer(tmp_path, m)._plain_state_dict()

    assert set(sd) == set(m.state_dict())


def test_full_save_and_reload_round_trip_through_disk(tmp_path):
    """End to end: what save_checkpoint writes is what Inference will load."""
    m = trained_lora_model()
    m.eval()
    x = torch.randint(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        expected = m(input_ids=x)

    trainer = make_trainer(tmp_path, m)
    trainer.training_state['losses'] = [1.0]
    trainer.training_state['val_losses'] = []
    trainer.save_checkpoint(epoch=0, step=1, loss=1.0)

    ckpt = torch.load(tmp_path / 'checkpoints' / '0.pth', weights_only=False)
    fresh = MiniDecoder()
    fresh.load_state_dict(ckpt['model_state_dict'], strict=True)
    fresh.eval()
    with torch.no_grad():
        assert torch.allclose(expected, fresh(input_ids=x), atol=1e-5)


def test_resuming_loads_a_plain_checkpoint_into_the_lora_model(tmp_path):
    """Resume path: plain keys must be routed to the base model, not the wrapper."""
    m = trained_lora_model()
    trainer = make_trainer(tmp_path, m)
    trainer.save_checkpoint(epoch=0, step=1, loss=1.0)

    fresh = wrap(MiniDecoder())
    resumed = make_trainer(tmp_path, fresh)
    resumed.load_checkpoint(str(tmp_path / 'checkpoints' / '0.pth'))  # must not raise

    assert any(p.requires_grad for p in fresh.parameters())
