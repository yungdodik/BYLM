"""
Unit tests for backend/pretrained_manager.py.

Nothing here may hit the network — huggingface_hub.snapshot_download is always
monkeypatched.
"""

from pathlib import Path

import pytest

import config
from backend import pretrained_manager


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Point the shared models cache at a throwaway directory per test."""
    monkeypatch.setattr(config, "MODELS_CACHE_DIR", tmp_path / "models_cache")


def _fake_snapshot_download(*, repo_id, local_dir, allow_patterns):
    """Stand-in for huggingface_hub.snapshot_download.

    Mirrors the REAL call we make: local_dir (plain files), never cache_dir
    (blobs + symlinks, which Windows cannot create without admin rights).
    """
    snap_dir = Path(local_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "config.json").write_text("{}")
    (snap_dir / "model.safetensors").write_bytes(b"fake-weights")
    return str(snap_dir)


def test_returns_snapshot_dir(monkeypatch):
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)
    result = pretrained_manager.download_pretrained_model("gpt2")
    assert (config.MODELS_CACHE_DIR / "gpt2" / "metadata.json").exists()
    # A plain directory of real files. The default HuggingFace layout
    # (blobs/ + symlinks/) cannot be created on Windows without admin rights,
    # so downloading into one would fail with a misleading "network" error.
    assert Path(result).is_dir()
    assert (Path(result) / "model.safetensors").is_file()
    assert not any(f.is_symlink() for f in Path(result).iterdir())
    assert "blobs" not in result


def test_second_call_reuses_cache_without_redownloading(monkeypatch):
    calls = []

    def counting_download(*, repo_id, local_dir, allow_patterns):
        calls.append(repo_id)
        return _fake_snapshot_download(repo_id=repo_id, local_dir=local_dir, allow_patterns=allow_patterns)

    monkeypatch.setattr("huggingface_hub.snapshot_download", counting_download)

    first = pretrained_manager.download_pretrained_model("gpt2-medium")
    second = pretrained_manager.download_pretrained_model("gpt2-medium")

    assert first == second
    assert len(calls) == 1


def test_reuse_message_reaches_callback(monkeypatch):
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)
    messages = []
    pretrained_manager.download_pretrained_model("gpt2", progress_callback=messages.append)
    messages.clear()
    pretrained_manager.download_pretrained_model("gpt2", progress_callback=messages.append)
    assert any("reusing" in m.lower() for m in messages)


def test_progress_strings_are_plain_language(monkeypatch):
    """Status strings say what is happening in words. The live percentage is the
    UI's download strip alone (ui/bridge/download_bus.py) — this callback used to
    duplicate it, which put two competing percentages on the wizard screen."""
    from tqdm import std as tqdm_std

    def download_with_progress_bar(*, repo_id, local_dir, allow_patterns):
        total = 3_221_225_472  # 3 GB, deliberately a number that must not leak
        bar = tqdm_std.tqdm(total=total, unit='B', desc='Downloading')
        bar.update(int(total * 0.41))
        bar.close()
        return _fake_snapshot_download(repo_id=repo_id, local_dir=local_dir, allow_patterns=allow_patterns)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download_with_progress_bar)

    messages = []
    pretrained_manager.download_pretrained_model("gpt2-large", progress_callback=messages.append)

    assert messages, "expected at least one progress message"
    for m in messages:
        assert "3221225472" not in m
        assert "%" not in m
    assert any("GPT-2 Large" in m for m in messages)


def test_failed_download_raises_actionable_error(monkeypatch):
    def broken_download(*, repo_id, cache_dir, allow_patterns):
        raise OSError("Connection refused")

    monkeypatch.setattr("huggingface_hub.snapshot_download", broken_download)

    with pytest.raises(RuntimeError) as excinfo:
        pretrained_manager.download_pretrained_model("gpt2")

    message = str(excinfo.value).lower()
    assert "internet" in message or "connection" in message
    assert "gpt-2" in message or "gpt2" in message


def test_assess_model_supported():
    ok, reason = pretrained_manager.assess_model("gpt2", ["config.json", "model.safetensors"], False)
    assert ok is True
    assert reason == ""


def test_assess_model_gated():
    ok, reason = pretrained_manager.assess_model("gpt2", ["model.safetensors"], True)
    assert ok is False
    assert "account" in reason.lower()


def test_assess_model_no_usable_weights():
    ok, reason = pretrained_manager.assess_model("gpt2", ["model.gguf"], False)
    assert ok is False
    assert "gguf" not in reason.lower()  # jargon-free
    assert reason  # still says something


def test_assess_model_unknown_architecture():
    ok, reason = pretrained_manager.assess_model("some_brand_new_arch", ["model.safetensors"], False)
    assert ok is False
    assert reason


def test_assess_model_bin_weights_ok():
    ok, reason = pretrained_manager.assess_model("gpt2", ["pytorch_model.bin"], False)
    assert ok is True
    assert reason == ""


class TestAssessModelRejectsPrequantized:
    """A pre-compressed repo (AWQ, GPTQ, ...) must never come back `supported`.

    block_hf.py's plain_state_dict can only un-compress bitsandbytes layers, so
    fine-tuning one of these writes a checkpoint of raw packed bytes that loads
    WITHOUT ERROR and generates gibberish. There is no error to catch later —
    this check is the only thing standing between the user and that file.
    """

    WEIGHTS = ["config.json", "model.safetensors"]

    def test_awq_by_config(self):
        ok, reason = pretrained_manager.assess_model(
            "llama", self.WEIGHTS, False,
            config={"model_type": "llama", "quantization_config": {"quant_method": "awq"}})
        assert ok is False
        assert "awq" not in reason.lower()      # jargon-free
        assert "shrunk" in reason.lower()

    def test_gptq_by_tag_when_config_omits_it(self):
        # The Hub's `config` payload is a subset of config.json and often has no
        # quantization_config at all — the tag is what actually catches these.
        ok, _ = pretrained_manager.assess_model(
            "qwen2", self.WEIGHTS, False, config={"model_type": "qwen2"}, tags=["gptq", "text-generation"])
        assert ok is False

    def test_bitsandbytes_prequantized(self):
        ok, _ = pretrained_manager.assess_model(
            "mistral", self.WEIGHTS, False,
            config={"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}})
        assert ok is False

    def test_full_size_model_still_passes(self):
        # The point of the filter is to reject the shrunk COPY, not the family.
        ok, reason = pretrained_manager.assess_model(
            "llama", self.WEIGHTS, False,
            config={"model_type": "llama"}, tags=["text-generation", "conversational"])
        assert ok is True and reason == ""

    def test_defaults_stay_permissive(self):
        # Called with no config/tags (the old 3-arg signature) nothing is rejected.
        ok, _ = pretrained_manager.assess_model("gpt2", self.WEIGHTS, False)
        assert ok is True


def test_search_models_shape(monkeypatch):
    class FakeSibling:
        def __init__(self, name):
            self.rfilename = name

    class FakeSafetensors:
        total = 124_439_808        # what the Hub reports for real GPT-2

    class FakeModelInfo:
        id = "openai-community/gpt2"
        downloads = 100
        likes = 5
        gated = False
        config = {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2"}
        siblings = [FakeSibling("config.json"), FakeSibling("model.safetensors")]
        safetensors = FakeSafetensors()

    def fake_list_models(self, **kwargs):
        assert kwargs["filter"] == "transformers"
        return [FakeModelInfo()]

    monkeypatch.setattr("huggingface_hub.HfApi.list_models", fake_list_models)

    results = pretrained_manager.search_models("gpt2", limit=5)
    assert len(results) == 1
    entry = results[0]
    for key in ("id", "name", "description", "downloads", "likes", "supported",
                "reason", "num_params"):
        assert key in entry
    assert entry["supported"] is True
    # The size is the number that tells the user whether it fits their card.
    assert entry["num_params"] == 124_439_808
    assert "0.1B parameters" in entry["description"]
    assert "GB to load" in entry["description"]


def test_search_result_says_so_when_the_size_is_unknown(monkeypatch):
    """Older repos publish no parameter count. Say that rather than guess."""
    assert "size unknown" in pretrained_manager._size_label(None)
    assert "size unknown" in pretrained_manager._size_label(0)
    # And a tiny model reads in MB, not "0.0 GB".
    assert "MB to load" in pretrained_manager._size_label(2_000_000)


@pytest.mark.skip(
    reason="the isolated-cache fixture above always points MODELS_CACHE_DIR at a "
           "fresh tmp_path, so there's no real pre-populated cache to probe from "
           "inside this test session without a network call to seed it first; "
           "reuse-without-download is already covered by the mocked tests above"
)
def test_real_cache_reuse_never_downloads():
    pass
