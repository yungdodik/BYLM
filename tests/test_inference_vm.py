"""Tests for InferenceVM's "ready-made HuggingFace model" path (generateFromHub).

Mocks `backend.model_loader.load_pretrained_for_inference` -- no network, no
real model -- and drives InferenceVM the way QML does, pumping the Qt event
loop with the same `_pump_until` helper test_inference_load.py uses.
"""
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

from ui.bridge.inference_vm import InferenceVM  # noqa: E402


@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


def _pump_until(app, predicate, timeout=20):
    t0 = time.time()
    while not predicate() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return predicate()


class _FakeLoaded:
    """Stand-in for backend.model_loader.LoadedModel."""

    def __init__(self, raise_on_release=False):
        self.model = object()
        self.tokenizer = object()
        self.device = "cpu"
        self.model_config = {"context_window": 16}
        self.released = False
        self._raise_on_release = raise_on_release

    def release(self):
        self.released = True
        if self._raise_on_release:
            raise RuntimeError("boom on release")


def _fake_generate_ok(model, tokenizer, prompt, **kwargs):
    on_token = kwargs["on_token"]
    for piece in ("hel", "lo"):
        on_token(piece)


def _fake_generate_raises(model, tokenizer, prompt, **kwargs):
    raise RuntimeError("generation blew up")


def test_generate_from_hub_success_streams_tokens_and_ends_not_busy(app, monkeypatch):
    fake = _FakeLoaded()
    monkeypatch.setattr(
        "backend.model_loader.load_pretrained_for_inference",
        lambda repo_id, device_setting="auto", progress_callback=None: fake,
    )
    monkeypatch.setattr("backend.text_generator.generate", _fake_generate_ok)

    vm = InferenceVM()
    vm.generateFromHub("gpt2", "hello", 5, 0.9, 20, True)
    thread = vm._thread
    assert thread is not None, "generateFromHub() did not start a worker thread"

    finished = _pump_until(app, lambda: not vm.busy and not thread.isRunning())
    assert finished, f"generation never finished (status={vm.status!r})"
    assert not vm.status.startswith("Error"), f"unexpected failure: {vm.status}"
    assert vm.output == "hello"
    assert fake.released, "model was not released after a successful generation"


def test_generate_from_hub_load_failure_surfaces_message_and_clears_busy(app, monkeypatch):
    def _boom(repo_id, device_setting="auto", progress_callback=None):
        raise RuntimeError("no such repo: totally/bogus")

    monkeypatch.setattr(
        "backend.model_loader.load_pretrained_for_inference", _boom)

    vm = InferenceVM()
    vm.generateFromHub("totally/bogus", "hello", 5, 0.9, 20, True)
    thread = vm._thread
    assert thread is not None

    finished = _pump_until(app, lambda: not vm.busy and not thread.isRunning())
    assert finished
    assert vm.status.startswith("Error"), f"expected an error status, got {vm.status!r}"
    assert "bogus" in vm.status
    assert not vm.busy


def test_generate_from_hub_ignores_second_call_while_busy(app, monkeypatch):
    started = {"count": 0}

    def _slow_load(repo_id, device_setting="auto", progress_callback=None):
        started["count"] += 1
        # Block briefly so the thread is still "running" when we call again.
        time.sleep(0.2)
        return _FakeLoaded()

    monkeypatch.setattr(
        "backend.model_loader.load_pretrained_for_inference", _slow_load)
    monkeypatch.setattr("backend.text_generator.generate", _fake_generate_ok)

    vm = InferenceVM()
    vm.generateFromHub("gpt2", "hello", 5, 0.9, 20, True)
    first_thread = vm._thread
    assert first_thread is not None

    # Fired while the first run is still loading -- must be a no-op.
    vm.generateFromHub("gpt2", "hello again", 5, 0.9, 20, True)
    assert vm._thread is first_thread, "a second call while busy must not start a new thread"

    _pump_until(app, lambda: not vm.busy and not first_thread.isRunning())
    assert started["count"] == 1, "the loader must only run once for the ignored second call"


def test_generate_from_hub_releases_model_even_when_generation_raises(app, monkeypatch):
    fake = _FakeLoaded()
    monkeypatch.setattr(
        "backend.model_loader.load_pretrained_for_inference",
        lambda repo_id, device_setting="auto", progress_callback=None: fake,
    )
    monkeypatch.setattr("backend.text_generator.generate", _fake_generate_raises)

    vm = InferenceVM()
    vm.generateFromHub("gpt2", "hello", 5, 0.9, 20, True)
    thread = vm._thread
    assert thread is not None

    finished = _pump_until(app, lambda: not vm.busy and not thread.isRunning())
    assert finished
    assert vm.status.startswith("Error"), f"expected an error status, got {vm.status!r}"
    assert "generation blew up" in vm.status
    assert fake.released, "model must be released even when generate() raises"


# --- the instruction-template wrap -------------------------------------------
# A model trained on instruction data only ever saw questions inside
# '### Instruction: ... ### Response:'. Feeding it a bare question is a shape it
# never learned, so it answers with another question. _conditioning() is the one
# place that wrapping happens; these pin it in all three states.
def _thread_for(project_path, prompt="What is a language model?", source="project"):
    from ui.bridge.inference_vm import _GenerateThread

    return _GenerateThread(
        str(project_path) if project_path else None, None, prompt,
        max_new_tokens=8, temperature=1.0, top_k=40, source=source,
    )


def _project_with(tmp_path, config):
    import json

    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


def test_prompt_is_wrapped_when_the_project_was_trained_on_instructions(app, tmp_path):
    from backend.dataset_preprocessor import RESPONSE_MARKER, format_instruct

    proj = _project_with(tmp_path, {"instruct_format": True})
    fed = _thread_for(proj)._conditioning()

    assert fed == format_instruct("What is a language model?")
    assert fed.rstrip().endswith(RESPONSE_MARKER)   # the model's turn starts here
    assert "What is a language model?" in fed


def test_prompt_is_untouched_without_the_flag(app, tmp_path):
    proj = _project_with(tmp_path, {"dataset_name": "wikitext-2"})
    assert _thread_for(proj)._conditioning() == "What is a language model?"


def test_hub_model_is_never_wrapped(app, tmp_path):
    # A ready-made Hub model has no project, so there is nothing that could say
    # it was trained on instructions -- and a stray flag must not reach it.
    proj = _project_with(tmp_path, {"instruct_format": True})
    thread = _thread_for(proj, source="pretrained")
    assert thread._conditioning() == "What is a language model?"


def test_a_missing_config_falls_back_to_the_raw_prompt(app, tmp_path):
    # No config.json at all: a worse answer is fine, a failed generation is not.
    assert _thread_for(tmp_path)._conditioning() == "What is a language model?"
