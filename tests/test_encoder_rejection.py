"""Encoders and translators must not reach the fine-tune path.

bert, bart and mvp all PASS every stage of tools/compat_scan.py — they build,
attach adapters, take a step, fold and reload at float32 noise. They are still
wrong: none was trained autoregressively, so the user would watch the loss fall
and get garbage text. The sweep proves the machinery survives an architecture,
never that its output is worth anything.

The rule is derived from transformers' own mappings rather than hand-listed, so
these tests pin the RULE, not a census of names — a frozen list of every
verified architecture would fail on any transformers upgrade that adds or
renames a model_type, which is noise rather than signal.
"""
import pytest

from backend.pretrained_manager import assess_model

WEIGHTS = ["model.safetensors"]

# bert/mvp are also in the masked-LM mapping, bart/mvp also in seq2seq.
ENCODERS = ["bert", "bart", "mvp"]
# Measured-good decoders from the fp32 sweep (67/67, docs/model-compat-scan.md).
DECODERS = ["gpt2", "qwen3", "llama", "mistral"]


@pytest.mark.parametrize("model_type", ENCODERS)
def test_encoder_refused_for_training(model_type):
    ok, reason = assess_model(model_type, WEIGHTS, gated=False)
    assert not ok
    assert "continue text" in reason


@pytest.mark.parametrize("model_type", DECODERS)
def test_decoder_still_offered(model_type):
    ok, reason = assess_model(model_type, WEIGHTS, gated=False)
    assert ok, f"{model_type} was refused: {reason}"


@pytest.mark.parametrize("model_type", ENCODERS + ["mamba", "jamba", "xlnet"])
def test_inference_does_not_inherit_training_refusals(model_type):
    """Inference only has to LOAD a model. Refusing these there contradicts the
    app's own wording and costs the user a model that would have generated."""
    ok, _ = assess_model(model_type, WEIGHTS, gated=False, for_training=False)
    assert ok


def test_inference_still_refuses_what_cannot_load():
    """The split is about trainability, not a blanket relaxation."""
    # Tokenizer class is gone from this transformers version — neither path works.
    assert not assess_model("cpmant", WEIGHTS, gated=False, for_training=False)[0]
    # Gated, and no loadable weights: both hold on both paths.
    assert not assess_model("gpt2", WEIGHTS, gated=True, for_training=False)[0]
    assert not assess_model("gpt2", ["model.gguf"], gated=False, for_training=False)[0]
