"""Characterization test for the "load a trained model and run it" path.

This exercises the REAL `InferenceVM` end to end against a real tiny project:
a genuine `tokenizers` WordLevel tokenizer, a real `defs.py` produced by
`ArchitectureBuilder.generate_model_file`, and a real checkpoint saved in the
same shape `ModelTrainer.save_checkpoint` writes.

Written BEFORE any refactor of the load path (see backend/model_loader.py) so
it pins today's externally-visible behaviour. Run against unmodified source
first; it must be green before anything moves.

Reuses the tokenizer/defs helpers from test_architecture_builder.py rather
than inventing a second fixture style.
"""
import json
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

import config  # noqa: E402
from backend import architecture_builder  # noqa: E402
from backend import model_loader  # noqa: E402
from backend import text_generator  # noqa: E402
from tests.test_architecture_builder import _write_tokenizer, _import_defs  # noqa: E402
from ui.bridge.inference_vm import InferenceVM  # noqa: E402


@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


TINY_CONFIG = {
    'arch_type': 'gpt2', 'vocab_size': 100, 'n_layers': 2, 'd_model': 32,
    'n_heads': 2, 'context_window': 16,
}


def _make_project(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / 'config.json').write_text(json.dumps(
        {'model_config': TINY_CONFIG, 'hyperparameters': {}}))
    _write_tokenizer(project, TINY_CONFIG['vocab_size'])
    architecture_builder.generate_model_file(TINY_CONFIG, str(project))
    return project


def _make_checkpoint(project, rename_key=None):
    """A real checkpoint, laid out exactly as ModelTrainer.save_checkpoint writes
    it (model_state_dict / optimizer_state_dict / epoch / global_step / loss)."""
    import torch
    defs = _import_defs(str(project / 'defs.py'), 'bylm_test_ckpt_setup')
    state = dict(defs.model.state_dict())
    if rename_key:
        old_key = next(iter(state))
        state[rename_key] = state.pop(old_key)
    ckpt = {
        'epoch': 0,
        'global_step': 1,
        'model_state_dict': state,
        'optimizer_state_dict': defs.optimizer.state_dict(),
        'loss': 1.0,
    }
    ck_dir = project / 'checkpoints'
    ck_dir.mkdir(exist_ok=True)
    path = ck_dir / '1.pth'
    torch.save(ckpt, path)
    return path


def _pump_until(app, predicate, timeout=20):
    t0 = time.time()
    while not predicate() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return predicate()


def test_inference_load_and_generate_end_to_end(app, tmp_path):
    """Real load, real generate, real release — driven the way QML does."""
    project = _make_project(tmp_path)
    ckpt = _make_checkpoint(project)

    vm = InferenceVM()
    vm.generate(str(project), str(ckpt), "hello", 20, 0.9, 20)
    thread = vm._thread
    assert thread is not None, "generate() did not start a worker thread"

    # Wait for the actual QThread to finish (not just the busy flag) — the
    # worker's `finally` (which releases the model) runs on the worker thread
    # right after `done` is emitted, and the queued `done` signal can reach
    # the main thread slightly before or after that `finally` completes.
    finished = _pump_until(app, lambda: not vm.busy and not thread.isRunning())

    assert finished, f"generation never finished (status={vm.status!r})"
    assert not vm.status.startswith("Error"), f"unexpected failure: {vm.status}"
    assert vm.status in ("Done.", "Stopped.")
    assert isinstance(vm.output, str) and len(vm.output) > 0, \
        "generation produced no text"
    # release() ran in the worker's finally and dropped the loaded-model reference.
    assert thread.loaded is None, "model was not released after generation"


def test_loading_for_inference_does_not_build_the_training_data(
        app, tmp_path, monkeypatch):
    """Loading for inference must not build the training dataloaders — the
    dataset may not be cached any more, and rebuilding it would fail the load.

    The VM drops the module from sys.modules as soon as it is done with it, so
    catch it on the way out of exec_defs instead."""
    import backend.model_loader as ml

    project = _make_project(tmp_path)
    ckpt = _make_checkpoint(project)

    real_exec_defs = ml.exec_defs
    seen = {}

    def spy(project, **kwargs):
        seen['module'] = real_exec_defs(project, **kwargs)
        return seen['module']

    monkeypatch.setattr(ml, 'exec_defs', spy)

    vm = InferenceVM()
    vm.generate(str(project), str(ckpt), "hi", 3, 0.0, 10)
    _pump_until(app, lambda: not vm.busy)

    defs = seen.get('module')
    assert defs is not None, "defs.py was never exec'd"
    assert defs.BUILD_DATA is False, "defs.py must be exec'd with BUILD_DATA=False"
    assert defs.data_train is None, "the dataloaders must not have been built"


def test_a_mismatched_checkpoint_raises_instead_of_loading_a_random_model(app, tmp_path):
    """strict=True: a renamed key must fail loudly, not silently produce a
    randomly-initialised model that emits gibberish."""
    project = _make_project(tmp_path)
    ckpt = _make_checkpoint(project, rename_key='this_key_does_not_exist_in_the_model')

    vm = InferenceVM()
    vm.generate(str(project), str(ckpt), "hi", 3, 0.0, 10)
    _pump_until(app, lambda: not vm.busy)

    assert vm.status.startswith("Error"), \
        f"a mismatched checkpoint must surface as an error, got: {vm.status!r}"
    assert vm.output == ""


def test_load_pretrained_for_inference_runs_a_real_hub_model(tmp_path, monkeypatch):
    """No project, no checkpoint -- just a ready-made model straight off the
    Hub. Proves `model_loader._HFCausalWrapper` really speaks text_generator's
    language: a real `generate()` call produces text, the KV-cache path (`use_
    cache=True`) gives the EXACT same tokens as the no-cache path (the cache
    plumbing is what a HF wrapper most often gets wrong), and `.release()` can
    be called twice without blowing up.

    Skipped, not failed, if this tiny test model isn't already sitting in the
    local HuggingFace cache -- this test must never trigger a download.
    """
    hub = pytest.importorskip('huggingface_hub')
    from transformers import AutoTokenizer

    repo = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
    try:
        snapshot = hub.snapshot_download(repo, local_files_only=True)
        AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception:
        pytest.skip(f'{repo} is not cached locally; refusing to download')

    # Point the shared pretrained-model cache at a throwaway folder and
    # pre-seed it with the snapshot we already have, so
    # download_pretrained_model() reuses it instead of reaching the network.
    monkeypatch.setattr(config, 'MODELS_CACHE_DIR', tmp_path / 'models_cache')
    shared_dir = (tmp_path / 'models_cache') / repo.replace('/', '__')
    shared_dir.mkdir(parents=True)
    (shared_dir / 'metadata.json').write_text(json.dumps(
        {'model_name': repo, 'snapshot_dir': snapshot}))

    loaded = model_loader.load_pretrained_for_inference(repo, device_setting='cpu')
    try:
        assert loaded.model_config['repo_id'] == repo
        ctx = loaded.model_config['context_window']
        assert ctx > 0

        kwargs = dict(max_new_tokens=8, temperature=0.0, ctx_len=ctx,
                      device=loaded.device)
        out_cached = text_generator.generate(
            loaded.model, loaded.tokenizer, "hello", use_cache=True, **kwargs)
        out_uncached = text_generator.generate(
            loaded.model, loaded.tokenizer, "hello", use_cache=False, **kwargs)

        assert isinstance(out_cached, str)
        assert out_cached == out_uncached, \
            "the KV-cache path must produce the exact same tokens as no-cache"
    finally:
        loaded.release()
        loaded.release()  # must be safe to call more than once
