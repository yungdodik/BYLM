"""Unit tests for NewProjectVM — the New Project wizard ViewModel.

These exercise the VM directly (no display, no QML) under an offscreen Qt app.
Config paths are redirected by pointing APPDATA at a temp dir BEFORE importing
config/backend, so real project folders + config.json are written under tmp.

Heavy backend calls (dataset download, preprocessing, tokenizer training,
pretrained tokenizer download) are monkeypatched: the mocks record their args
(proving the VM plumbs them correctly) and create the on-disk markers the VM's
workflow gating checks — so we prove the wiring without torch/tokenizers/network.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_new_project_vm.py -v
"""

import os
import sys
import json
import time
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

# Make the project root importable
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

import backend.dataset_manager as dc_mod  # noqa: E402
import backend.project_manager as pm_mod  # noqa: E402
import backend.tokenizer_manager as tok_mod  # noqa: E402
from ui.bridge.new_project_vm import NewProjectVM  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


@pytest.fixture
def tmp_projects(tmp_path, monkeypatch):
    """Redirect ProjectManager's data dir + registry into a temp dir, so real
    project folders/config.json are written under tmp (config.py is imported at
    process start with the real APPDATA, so we patch the manager globals here)."""
    root = tmp_path / "ml_app"
    (root / "projects").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pm_mod, "USER_DATA_DIR", root, raising=True)
    monkeypatch.setattr(pm_mod, "PROJECTS_FILE", root / "projects.json", raising=True)
    return root


@pytest.fixture
def calls():
    """Shared record of backend calls made by the VM."""
    return {"download": [], "preprocess": [], "train_tok": [], "load_pre": [],
            "download_model": [], "search_models": [], "resolve_architecture": []}


@pytest.fixture
def patched(tmp_projects, monkeypatch, calls):
    """Monkeypatch the heavy backend methods with recording fakes that also
    write the filesystem markers the VM's gating checks. Depends on tmp_projects
    so all project I/O stays under the temp dir."""

    def fake_download(self, dataset_name, config=None, project_path=None,
                      progress_callback=None, **kw):
        calls["download"].append({"dataset": dataset_name,
                                   "project_path": project_path})
        if progress_callback:
            progress_callback("downloading (mock)")
        return {"mock_dataset": dataset_name}

    def fake_preprocess(self, dataset_name, methods, project_path,
                        progress_callback=None, regex='', source_path=None,
                        choice=None):
        calls["preprocess"].append({"dataset": dataset_name,
                                    "methods": list(methods),
                                    "project_path": project_path,
                                    "regex": regex, "source_path": source_path,
                                    "choice": choice})
        # Create the preprocessed-dataset marker the gating checks for.
        d = Path(project_path) / "datasets" / f"{dataset_name}_preprocessed"
        d.mkdir(parents=True, exist_ok=True)
        (d / "dataset_info.json").write_text("{}")
        return True, "preprocessed (mock)"

    def fake_train_tok(tokenizer_type, project_path, vocab_size,
                       special_tokens=None, progress_callback=None):
        calls["train_tok"].append({"type": tokenizer_type,
                                    "project_path": project_path,
                                    "vocab_size": vocab_size,
                                    "special_tokens": special_tokens})
        tok_dir = Path(project_path) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        (tok_dir / "metadata.json").write_text(json.dumps({
            "source": "custom", "type": tokenizer_type,
            "vocab_size": vocab_size,
            "special_tokens": special_tokens or ["[UNK]", "[PAD]"],
        }))
        return str(tok_dir)

    def fake_load_pre(model_name, project_path, progress_callback=None):
        calls["load_pre"].append({"model_name": model_name,
                                  "project_path": project_path})
        tok_dir = Path(project_path) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        (tok_dir / "metadata.json").write_text(json.dumps({
            "source": "pretrained", "type": "pretrained",
            "model_name": model_name, "vocab_size": 50257,
        }))
        return str(tok_dir)

    def fake_download_model(model_name, progress_callback=None):
        calls["download_model"].append({"model_name": model_name})
        return f"/fake/snapshots/{model_name}"

    def fake_search_models(query="", limit=50, for_training=True):
        calls["search_models"].append({"query": query, "limit": limit,
                                       "for_training": for_training})
        return [
            {"id": "org/hub-model", "name": "org/hub-model",
             "description": "text-generation · 42 downloads",
             "downloads": 42, "likes": 1, "supported": True, "reason": ""},
            {"id": "org/unsupported-model", "name": "org/unsupported-model",
             "description": "unknown kind · 1 downloads",
             "downloads": 1, "likes": 0, "supported": False,
             "reason": "This model's design isn't one this app knows how to load."},
        ]

    def fake_resolve_architecture(snapshot_dir):
        calls["resolve_architecture"].append({"snapshot_dir": snapshot_dir})
        # A large real-world context window (e.g. Qwen-sized) to prove the
        # wizard clamps it rather than passing it straight through.
        return {"vocab_size": 151936, "n_layers": 8, "d_model": 512,
                "n_heads": 8, "max_context": 32768}

    monkeypatch.setattr(dc_mod.DatasetManager, "download_dataset", fake_download)
    monkeypatch.setattr(dc_mod.DatasetManager, "preprocess_and_save", fake_preprocess)
    monkeypatch.setattr(tok_mod, "train_tokenizer", fake_train_tok)
    monkeypatch.setattr(tok_mod, "load_pretrained_tokenizer", fake_load_pre)

    # backend.pretrained_manager (another agent's module) may not exist on disk
    # yet — new_project_vm imports it lazily inside the hf work function, so a
    # fake module planted in sys.modules is enough to test the VM's plumbing
    # without a real network call or depending on that module's completion.
    fake_pm = types.ModuleType("backend.pretrained_manager")
    fake_pm.download_pretrained_model = fake_download_model
    fake_pm.search_models = fake_search_models
    fake_pm.resolve_architecture = fake_resolve_architecture
    monkeypatch.setitem(sys.modules, "backend.pretrained_manager", fake_pm)
    return calls


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_unique = [0]


def _name(prefix):
    _unique[0] += 1
    return f"{prefix}_{_unique[0]}_{int(time.time() * 1000) % 100000}"


def _advance(vm, app, timeout=30):
    """Press Next and, if the step runs an off-thread op, pump events until done."""
    vm.next()
    t0 = time.time()
    while vm.busy and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def _read_config(vm):
    return json.loads((Path(vm.projectPath) / "config.json").read_text())


# ---------------------------------------------------------------------------
# Step-list shape for both modes
# ---------------------------------------------------------------------------
def test_initial_step_list_has_three_dots(app, patched):
    """Before a branch is chosen the sidebar shows Name, Build type and a
    placeholder standing for the rest of the setup — not just two dots."""
    vm = NewProjectVM()
    vm.startNew()
    assert vm.stepCount == 3
    assert vm.steps == ["Name", "Build type", "Configure"]
    # The placeholder must not make the branch step look like the last one,
    # which would label the Next button "Finish".
    vm.nameInput = _name("three_dots")
    _advance(vm, app)
    assert vm.currentStepId == "branch"
    assert vm.isLastStep is False


def test_third_dot_unfolds_into_the_branch_steps(app, patched):
    """Choosing a path replaces the single placeholder with that path's steps."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("unfold")
    _advance(vm, app)
    assert vm.stepCount == 3
    vm.modeInput = "scratch"
    _advance(vm, app)
    assert vm.stepCount == 7          # 3 -> the scratch branch's real steps
    # ...and the placeholder is gone rather than lingering as a dead step.
    assert "Configure" not in vm.steps


def test_step_list_scratch(app, patched):
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("scratch_steps")
    _advance(vm, app)                       # name -> branch
    vm.modeInput = "scratch"
    _advance(vm, app)                       # commit branch
    assert vm.mode == "scratch"
    assert vm.steps == ["Name", "Build type", "Dataset", "Preprocess",
                        "Tokenizer", "Architecture", "Hyperparameters"]
    assert vm.stepCount == 7


def test_overlapping_previews_do_not_destroy_a_running_thread(app, patched):
    """Regression: rapid preview requests crashed with
    "QThread: Destroyed while thread is still running".

    The thread was stored in a single attribute, so a second request freed the
    first one mid-run. Fire several slow previews back to back and let them all
    finish — under the old code this aborted the process.
    """
    import time

    vm = NewProjectVM()
    vm.startNew()

    started = []

    def slow_work(n=0):
        started.append(n)
        time.sleep(0.05)
        return [{"text": f"sample {n}"}]

    # Five overlapping requests, each superseding the last.
    for i in range(5):
        vm._start_preview_async(lambda i=i: slow_work(i),
                                lambda r: vm._set_preview(kind="dataset",
                                                          lines=[{"label": "x",
                                                                  "value": str(r)}]),
                                "dataset")

    deadline = time.time() + 10
    while time.time() < deadline and vm._threads:
        app.processEvents()
        time.sleep(0.01)

    assert not vm._threads, "worker threads were never released"
    assert len(started) == 5
    # Only the newest request may paint; stale ones are dropped.
    assert "sample 4" in vm.preview["lines"][0]["value"]


def test_dataset_preview_loads_once_per_selection(app, patched):
    """The step-change handler, Component.onCompleted and the row click all
    call refreshPreview; the dataset must still only be loaded once."""
    vm = NewProjectVM()
    vm.startNew()
    vm._draft.mode = "scratch"
    vm._step = vm._step_ids().index("dataset")
    vm._draft.dataset_input = "wikitext-2"

    calls = []
    vm._start_preview_async = lambda work, show, kind: calls.append(kind)

    vm.refreshPreview()
    vm.refreshPreview()
    vm.refreshPreview()
    assert calls == ["dataset"], f"reloaded {len(calls)}x for one selection"

    # A different dataset is a real change and must load.
    vm._draft.dataset_input = "tiny_shakespeare"
    vm.refreshPreview()
    assert len(calls) == 2


def test_preview_rebuilds_after_a_step_that_has_none(app, patched):
    """Stepping through a builder-less step (tokenizer) blanks the pane, so it
    must also drop the cache key — otherwise the step you came from sees a key
    that still "matches" a payload that is gone and never repaints."""
    vm = NewProjectVM()
    vm.startNew()
    vm._draft.mode = "scratch"
    ids = vm._step_ids()
    vm._step = ids.index("dataset")
    vm._draft.dataset_input = "wikitext-2"

    calls = []
    vm._start_preview_async = lambda work, show, kind: calls.append(kind)

    vm.refreshPreview()
    assert calls == ["dataset"]

    vm._step = ids.index("tokenizer")     # no _preview_tokenizer builder
    vm.refreshPreview()
    assert vm.preview["kind"] == "" and vm.preview["lines"] == []

    vm._step = ids.index("dataset")       # back again: must reload, not sit blank
    vm.refreshPreview()
    assert calls == ["dataset", "dataset"]


def test_architecture_preview_reports_size(app, patched):
    """The size/VRAM estimate the old ArchitectureDialog showed is back, and it
    tracks edits to the parameters."""
    vm = NewProjectVM()
    vm.startNew()
    vm._step = 0
    vm._draft.mode = "scratch"
    vm._step = vm._step_ids().index("architecture")

    vm.archLayers = 6
    vm.archDModel = 512
    vm.archHeads = 8
    vm.refreshPreview()
    small = vm.preview
    assert small["kind"] == "architecture"
    labels = [r["label"] for r in small["lines"]]
    # The memory row is now two distinct numbers: peak memory to train (at an
    # assumed batch of 16) vs. the size of a saved checkpoint.
    assert "Parameters" in labels
    assert "GPU memory to train (batch 16)" in labels
    assert "Saved checkpoint file" in labels

    # A bigger model must report more parameters.
    def params(p):
        return next(r["value"] for r in p["lines"] if r["label"] == "Parameters")

    vm.archLayers = 24
    vm.refreshPreview()
    assert float(params(vm.preview).rstrip("M")) > float(params(small).rstrip("M"))


def test_architecture_preview_flags_head_mismatch(app, patched):
    """d_model must divide by heads — the preview says so instead of failing
    silently at save time."""
    vm = NewProjectVM()
    vm.startNew()
    vm._draft.mode = "scratch"
    vm._step = vm._step_ids().index("architecture")
    vm.archDModel = 513          # not divisible by 8
    vm.archHeads = 8
    vm.refreshPreview()
    assert "divide" in vm.preview["error"].lower()


def test_preview_never_raises_on_a_broken_step(app, patched, monkeypatch):
    """A preview is decoration: if it fails it must surface as text, not kill
    the wizard step."""
    import ui.bridge.new_project_vm as vm_mod

    vm = NewProjectVM()
    vm.startNew()
    vm._draft.mode = "scratch"
    vm._step = vm._step_ids().index("architecture")

    def _boom(cfg):
        raise AttributeError("forced for test")

    monkeypatch.setattr(vm_mod.estimates, "estimate_model_size", _boom)
    vm.refreshPreview()                  # must not raise
    assert vm.preview["error"]


def test_step_list_finetune(app, patched):
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("finetune_steps")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    assert vm.mode == "finetune"
    assert vm.steps == ["Name", "Build type", "Dataset", "Preprocess",
                        "Base model", "Hyperparameters"]
    assert vm.stepCount == 6


# ---------------------------------------------------------------------------
# Full scratch walkthrough — each step persists to config.json
# ---------------------------------------------------------------------------
def test_scratch_full_flow_persists_each_step(app, patched, calls):
    vm = NewProjectVM()
    vm.startNew()
    name = _name("scratch_flow")

    # Step 1: Name -> creates project folder + config.json
    assert vm.canAdvance is False              # empty name invalid
    vm.nameInput = name
    assert vm.canAdvance is True
    _advance(vm, app)
    assert vm.projectPath and Path(vm.projectPath, "config.json").exists()
    assert vm.currentStepId == "branch"

    # Step 2: Branch -> build_mode persisted
    vm.modeInput = "scratch"
    _advance(vm, app)
    assert _read_config(vm)["build_mode"] == "scratch"
    assert vm.currentStepId == "dataset"

    # Step 3: Dataset -> download called, dataset_name persisted
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)
    assert calls["download"] and calls["download"][-1]["dataset"] == "wikitext-2"
    assert calls["download"][-1]["project_path"] == vm.projectPath
    assert _read_config(vm)["dataset_name"] == "wikitext-2"
    assert vm.currentStepId == "preprocess"

    # Step 4: Preprocess -> preprocess_and_save called with methods, files written
    vm.preprocessMethods = ["normalize_whitespace", "remove_html_tags"]
    _advance(vm, app)
    assert calls["preprocess"][-1]["dataset"] == "wikitext-2"
    assert calls["preprocess"][-1]["methods"] == ["normalize_whitespace", "remove_html_tags"]
    assert any((Path(vm.projectPath) / "datasets").glob("*"))
    assert vm.currentStepId == "tokenizer"

    # Step 5: Tokenizer -> train_tokenizer called with correct args, config updated.
    # Default mode is now "pretrained"; this test covers the custom-training path.
    vm.tokenizerMode = "custom"
    vm.tokenizerType = "bpe"
    vm.vocabSize = 8000
    _advance(vm, app)
    tok_call = calls["train_tok"][-1]
    assert tok_call["type"] == "bpe"
    assert tok_call["vocab_size"] == 8000
    assert tok_call["project_path"] == vm.projectPath
    cfg = _read_config(vm)
    assert cfg["tokenizer"]["vocab_size"] == 8000
    assert vm.currentStepId == "architecture"

    # Step 6: Architecture -> model_config persisted (vocab from tokenizer), defs.py generated
    vm.archLayers = 6
    vm.archDModel = 512
    vm.archHeads = 8
    vm.archContext = 512
    _advance(vm, app)
    cfg = _read_config(vm)
    assert cfg["model_type"] == "custom"
    assert cfg["model_config"]["vocab_size"] == 8000     # sourced from tokenizer
    assert cfg["model_config"]["n_layers"] == 6
    assert Path(vm.projectPath, "defs.py").read_text().strip()  # regenerated
    assert vm.currentStepId == "hyperparameters"

    # Step 7 (last): Hyperparameters -> Finish emits finished(path) + persists
    finished = []
    vm.finished.connect(lambda p: finished.append(p))
    assert vm.isLastStep is True
    assert vm.canAdvance is True
    _advance(vm, app)
    assert finished == [vm.projectPath]
    cfg = _read_config(vm)
    assert "hyperparameters" in cfg and cfg["hyperparameters"]["optimizer"]
    assert cfg["hyperparameters"]["precision"] == "auto"  # default, unedited


# ---------------------------------------------------------------------------
# Full fine-tune walkthrough — base-model pick downloads tokenizer + saves config
# ---------------------------------------------------------------------------
def test_finetune_full_flow(app, patched, calls):
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("finetune_flow")
    _advance(vm, app)                          # name -> branch
    vm.modeInput = "finetune"
    _advance(vm, app)                          # -> dataset
    vm.datasetInput = "alpaca"
    _advance(vm, app)                          # -> preprocess
    vm.preprocessMethods = []
    _advance(vm, app)                          # -> model
    assert vm.currentStepId == "model"

    # Base model pick -> download_pretrained_model + load_pretrained_tokenizer
    # both called, model_config saved with the hf provenance + LoRA defaults.
    assert vm.baseSourceInput == "hf"           # default source
    vm.baseModelInput = "gpt2-small"
    assert vm.canAdvance is True
    _advance(vm, app)
    assert calls["download_model"][-1]["model_name"] == "gpt2"
    assert calls["load_pre"][-1]["model_name"] == "gpt2"
    cfg = _read_config(vm)
    assert cfg["model_config"]["vocab_size"] == 50257
    assert cfg["model_config"]["base_source"] == "hf"
    assert cfg["model_config"]["base_model_name"] == "gpt2"
    assert cfg["model_config"]["base_snapshot_dir"] == "/fake/snapshots/gpt2"
    assert cfg["model_config"]["lora"] == {"enabled": True, "r": 8,
                                            "alpha": 16, "dropout": 0.05}
    assert cfg["model_type"] == "gpt2"
    assert cfg["tokenizer"]["source"] == "pretrained"
    assert vm.currentStepId == "hyperparameters"

    # Finish
    finished = []
    vm.finished.connect(lambda p: finished.append(p))
    _advance(vm, app)
    assert finished == [vm.projectPath]


# ---------------------------------------------------------------------------
# Live HuggingFace Hub search — searchModels/selectModel + gating + the
# context-window clamp on an arbitrary (non-pinned) model.
# ---------------------------------------------------------------------------
def _wait_not_busy(vm, app, timeout=10):
    t0 = time.time()
    while vm._model_search.modelSearchBusy and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)


def test_hub_search_prepends_pinned_and_filters_unsupported(app, patched, calls):
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("hubsearch")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    assert vm.currentStepId == "model"

    vm._model_search.searchModels("hub", False)          # kicks off the async search
    _wait_not_busy(vm, app)
    assert calls["search_models"] and calls["search_models"][-1]["query"] == "hub"

    rows = vm._model_search.searchModels("hub", False)   # second call reads the landed results
    ids = {r["id"] for r in rows}
    assert {"gpt2-small", "gpt2-medium", "gpt2-large"} <= ids   # pinned always present
    assert "org/hub-model" in ids
    assert "org/unsupported-model" in ids

    hidden = vm._model_search.searchModels("hub", True)
    hidden_ids = {r["id"] for r in hidden}
    assert "org/unsupported-model" not in hidden_ids
    assert "org/hub-model" in hidden_ids
    assert "gpt2-small" in hidden_ids       # pinned models are always supported


def test_model_rows_never_starts_a_search(app, patched, calls):
    """The UI reads rows back every time a search lands. If reading also STARTED
    a search, each result would trigger the next one forever — a network loop
    with no exit. modelRows is the pure read; searchModels is the one with the
    side effect."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("norecurse")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)

    vm._model_search.searchModels("hub", False)
    _wait_not_busy(vm, app)
    before = len(calls["search_models"])

    for _ in range(5):
        rows = vm._model_search.modelRows(False)
        _wait_not_busy(vm, app)

    assert len(calls["search_models"]) == before, "modelRows must not hit the network"
    assert vm._model_search.modelSearchBusy is False
    assert "org/hub-model" in {r["id"] for r in rows}   # and it still returns the results


def test_model_pages_split_results_and_clamp_at_both_ends(app, patched, calls, monkeypatch):
    """25 per page, no page past the end, and filtering can't strand the view on
    a page that no longer exists."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("paging")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)

    # 60 fake results: every third one unsupported.
    vm._model_search._model_search_rows = [
        {"id": f"org/m{i}", "name": f"m{i}", "description": "", "downloads": 0,
         "likes": 0, "supported": (i % 3 != 0), "reason": "" if i % 3 else "nope"}
        for i in range(60)
    ]
    total = 60 + len(vm.PRETRAINED_MODELS)

    assert len(vm._model_search.modelRows(False)) == vm._model_search.MODEL_PAGE_SIZE
    assert vm._model_search.modelPageCount(False) == -(-total // vm._model_search.MODEL_PAGE_SIZE)
    first_page = [r["id"] for r in vm._model_search.modelRows(False)]

    vm._model_search.setModelPage(1, False)
    assert [r["id"] for r in vm._model_search.modelRows(False)] != first_page   # actually moved

    # Past the end clamps to the last page, not an empty list.
    vm._model_search.setModelPage(999, False)
    assert vm._model_search.modelPage == vm._model_search.modelPageCount(False) - 1
    assert vm._model_search.modelRows(False), "the last page must not be empty"

    # Filtering shrinks the list; the view must slide back into range.
    vm._model_search.setModelPage(vm._model_search.modelPageCount(False) - 1, False)
    rows = vm._model_search.modelRows(True)
    assert rows, "hiding unsupported models must not leave a blank page"
    assert all(r["supported"] for r in rows)

    vm._model_search.setModelPage(-5, False)
    assert vm._model_search.modelPage == 0


def test_hub_model_gating_requires_a_selected_supported_result(app, patched):
    """The Model step's rule must not accept arbitrary typed text, nor a search result the
    backend flagged unsupported — only a supported row we actually saw."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("hubgate")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    assert vm.currentStepId == "model"

    vm.baseModelInput = "someone/random-repo"    # never searched for
    assert vm.canAdvance is False

    vm._model_search.searchModels("hub", False)
    _wait_not_busy(vm, app)

    vm.baseModelInput = "org/unsupported-model"
    assert vm.canAdvance is False
    vm.baseModelInput = "org/hub-model"
    assert vm.canAdvance is True


def test_select_model_fetches_config_for_preview(app, patched, monkeypatch):
    """selectModel() fetches just the model's config (not the weights) off the
    UI thread, via transformers.AutoConfig — resolve_architecture() needs an
    already-downloaded snapshot, too heavy for a preview click."""
    import transformers

    class _FakeCfg:
        vocab_size = 32000
        num_hidden_layers = 4
        hidden_size = 256
        num_attention_heads = 4
        max_position_embeddings = 2048

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        lambda repo_id, **kw: _FakeCfg())

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("selectmodel")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    assert vm.currentStepId == "model"

    vm._model_search.searchModels("hub", False)
    _wait_not_busy(vm, app)

    vm.selectModel("org/hub-model")
    t0 = time.time()
    while "org/hub-model" not in vm._model_arch_cache and time.time() - t0 < 10:
        app.processEvents()
        time.sleep(0.005)

    assert vm.baseModelInput == "org/hub-model"
    p = vm.preview
    assert p["kind"] == "model"
    labels = {r["label"]: r["value"] for r in p["lines"]}
    assert labels["Layers"] == "4"
    assert labels["Hidden dim"] == "256"
    assert labels["Context window"] == "2048 tokens"


def test_finetune_hub_model_clamps_context_and_uses_own_tokenizer(app, patched, calls):
    """The one trap that changes training behaviour: an arbitrary Hub model's
    real context window (here 32768, Qwen-sized) must be clamped to 1024
    before it becomes CTX_LEN, and its tokenizer id is the model's own repo
    id — never the hardcoded 'gpt2' the pinned catalog uses."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("hubflow")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    assert vm.currentStepId == "model"

    vm._model_search.searchModels("hub", False)
    _wait_not_busy(vm, app)

    vm.baseModelInput = "org/hub-model"
    assert vm.canAdvance is True
    _advance(vm, app)

    assert calls["download_model"][-1]["model_name"] == "org/hub-model"
    assert calls["resolve_architecture"]
    assert calls["load_pre"][-1]["model_name"] == "org/hub-model"
    cfg = _read_config(vm)
    mc = cfg["model_config"]
    assert mc["base_source"] == "hf"
    assert mc["base_model_name"] == "org/hub-model"
    assert mc["vocab_size"] == 151936
    assert mc["n_layers"] == 8
    assert mc["d_model"] == 512
    assert mc["n_heads"] == 8
    assert mc["context_window"] == 1024      # clamped from 32768
    assert mc["lora"] == {"enabled": True, "r": 8, "alpha": 16, "dropout": 0.05}
    assert cfg["model_type"] == "hf"
    assert vm.currentStepId == "hyperparameters"


# ---------------------------------------------------------------------------
# Fine-tune from one of the user's OWN trained projects (not a fresh GPT-2)
# ---------------------------------------------------------------------------
def _finish_scratch_project_with_checkpoint(app, patched, name):
    """Build a small scratch project through Architecture (tokenizer + dims
    on disk), then drop in fake checkpoint files — training itself is not
    exercised here, only what ownModels()/_next_model_checkpoint read."""
    base = NewProjectVM()
    base.startNew()
    base.nameInput = name
    _advance(base, app)
    base.modeInput = "scratch"
    _advance(base, app)
    base.datasetInput = "wikitext-2"
    _advance(base, app)
    base.preprocessMethods = []
    _advance(base, app)
    base.tokenizerMode = "pretrained"
    base.baseTokenizerInput = "gpt2"
    _advance(base, app)                          # -> architecture
    base.archLayers = 4
    base.archDModel = 256
    base.archHeads = 4
    base.archContext = 128
    _advance(base, app)                          # architecture saved -> hyperparameters

    ckpt_dir = Path(base.projectPath) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "1.pth").write_bytes(b"fake")
    (ckpt_dir / "3.pth").write_bytes(b"fake")     # highest epoch -> preferred
    return base.projectPath


def test_own_models_excludes_projects_without_a_checkpoint(app, patched):
    """A project with a tokenizer and architecture but no checkpoint yet has
    nothing to continue training from, so it must not be listed."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("nocheckpoint")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm.tokenizerMode = "pretrained"
    vm.baseTokenizerInput = "gpt2"
    _advance(vm, app)                             # -> architecture
    vm.archLayers = 4
    vm.archDModel = 256
    vm.archHeads = 4
    vm.archContext = 128
    _advance(vm, app)                              # saved, still no checkpoint

    checker = NewProjectVM()
    checker.startNew()
    assert vm.projectPath not in {p["path"] for p in checker.ownModels()}


def test_finetune_from_own_checkpoint_copies_tokenizer_and_config(app, patched):
    base_path = _finish_scratch_project_with_checkpoint(
        app, patched, _name("basemodel"))

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("continues_own")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)                              # -> model
    assert vm.currentStepId == "model"

    vm.baseSourceInput = "checkpoint"
    assert base_path in {p["path"] for p in vm.ownModels()}
    assert vm.canAdvance is False                   # nothing picked yet
    vm.baseCheckpointInput = base_path
    assert vm.canAdvance is True                    # the "model" rule accepts it
    _advance(vm, app)

    cfg = _read_config(vm)
    mc = cfg["model_config"]
    assert mc["base_source"] == "checkpoint"
    # Highest-numbered epoch wins when there is no best.pth.
    assert mc["base_checkpoint"] == str(Path(base_path) / "checkpoints" / "3.pth")
    # Dimensions copied VERBATIM from the base project — they must match the
    # checkpoint exactly, never be re-derived.
    assert mc["n_layers"] == 4
    assert mc["d_model"] == 256
    assert mc["n_heads"] == 4
    assert mc["context_window"] == 128
    assert mc["lora"] == {"enabled": True, "r": 8, "alpha": 16, "dropout": 0.05}
    # Tokenizer copied from the base project, not re-downloaded.
    assert not patched["load_pre"] or patched["load_pre"][-1]["project_path"] != vm.projectPath
    tok_meta = json.loads((Path(vm.projectPath) / "tokenizer" / "metadata.json").read_text())
    base_tok_meta = json.loads((Path(base_path) / "tokenizer" / "metadata.json").read_text())
    assert tok_meta == base_tok_meta
    assert vm.currentStepId == "hyperparameters"


def test_finetune_own_checkpoint_prefers_best_pth(app, patched):
    base_path = _finish_scratch_project_with_checkpoint(
        app, patched, _name("basemodel_best"))
    (Path(base_path) / "checkpoints" / "best.pth").write_bytes(b"fake-best")

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("continues_best")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm.baseSourceInput = "checkpoint"
    vm.baseCheckpointInput = base_path
    _advance(vm, app)

    cfg = _read_config(vm)
    assert cfg["model_config"]["base_checkpoint"] == str(
        Path(base_path) / "checkpoints" / "best.pth")


# ---------------------------------------------------------------------------
# Gating: canAdvance validity + no forward skipping + back allowed
# ---------------------------------------------------------------------------
def test_name_validation_gating(app, patched):
    vm = NewProjectVM()
    vm.startNew()
    assert vm.canAdvance is False               # empty
    vm.nameInput = "bad name!!"
    assert vm.canAdvance is False               # invalid chars
    vm.nameInput = _name("valid")
    assert vm.canAdvance is True


def test_cannot_skip_locked_steps(app, patched):
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("skip")
    _advance(vm, app)                           # now on branch (step 1)
    assert vm.currentStep == 1
    vm.goToStep(5)                              # forward jump must be refused
    assert vm.currentStep == 1
    # dataset step is invalid with no selection -> Next does not advance
    vm.modeInput = "scratch"
    _advance(vm, app)                           # -> dataset (step 2)
    assert vm.currentStepId == "dataset"
    assert vm.canAdvance is False               # nothing selected
    before = vm.currentStep
    _advance(vm, app)                           # Next is a no-op (invalid)
    assert vm.currentStep == before


def test_back_navigation_allowed(app, patched):
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("back")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)                           # on dataset (step 2)
    assert vm.currentStep == 2
    vm.back()
    assert vm.currentStep == 1
    vm.goToStep(0)                              # jump back to a completed step
    assert vm.currentStep == 0
    # forward again through the normal path still works (project already created)
    _advance(vm, app)
    assert vm.currentStep == 1


# ---------------------------------------------------------------------------
# Resume: reopen a half-configured project at the first incomplete step
# ---------------------------------------------------------------------------
def _make_resumable(root, name, mode):
    """Create a project with build_mode + a downloaded+preprocessed dataset, but
    nothing past preprocess — so the first incomplete step is tokenizer (scratch)
    or model (finetune)."""
    pdir = root / "projects" / name
    pdir.mkdir(parents=True, exist_ok=True)
    cfg = {"project_name": name, "build_mode": mode,
           "dataset_name": "wikitext-2" if mode == "scratch" else "alpaca"}
    (pdir / "config.json").write_text(json.dumps(cfg))
    d = pdir / "datasets" / "d_preprocessed"
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text("{}")
    return str(pdir)


def test_resume_scratch_lands_on_tokenizer(app, tmp_projects):
    p = _make_resumable(tmp_projects, _name("resume_scratch"), "scratch")
    vm = NewProjectVM()
    vm.resumeProject(p)
    assert vm.mode == "scratch"
    assert vm.stepCount == 7
    assert vm.currentStepId == "tokenizer"   # name+branch+dataset+preprocess done
    assert vm.currentStep == 4
    assert vm.projectPath == p
    assert vm.datasetInput == "wikitext-2"   # input restored


def test_resume_finetune_lands_on_model(app, tmp_projects):
    p = _make_resumable(tmp_projects, _name("resume_finetune"), "finetune")
    vm = NewProjectVM()
    vm.resumeProject(p)
    assert vm.mode == "finetune"
    assert vm.stepCount == 6
    assert vm.currentStepId == "model"
    assert vm.currentStep == 4


def test_resume_restores_base_model_selection(app, tmp_projects):
    """Reopening a fine-tune project that already picked a base model must not
    show an empty selection — base_model_input/base_source_input come back
    from model_config, same as the architecture fields already do."""
    name = _name("resume_basemodel")
    pdir = tmp_projects / "projects" / name
    pdir.mkdir(parents=True, exist_ok=True)
    cfg = {"project_name": name, "build_mode": "finetune",
           "dataset_name": "alpaca",
           "model_config": {"base_source": "hf", "base_model_name": "org/hub-model",
                             "n_layers": 8, "d_model": 512, "n_heads": 8,
                             "context_window": 1024}}
    (pdir / "config.json").write_text(json.dumps(cfg))
    d = pdir / "datasets" / "d_preprocessed"
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text("{}")

    vm = NewProjectVM()
    vm.resumeProject(str(pdir))
    assert vm.baseSourceInput == "hf"
    assert vm.baseModelInput == "org/hub-model"


def test_resume_nameonly_lands_on_branch(app, tmp_projects):
    """A project created but not yet branched resumes at the Build type step."""
    pdir = tmp_projects / "projects" / _name("resume_nameonly")
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "config.json").write_text(json.dumps(
        {"project_name": pdir.name}))
    vm = NewProjectVM()
    vm.resumeProject(str(pdir))
    assert vm.mode == ""
    assert vm.currentStepId == "branch"
    assert vm.currentStep == 1


def test_projects_written_under_tmp(app, patched, tmp_projects):
    # Sanity: the project folder really lands under the temp dir, not user data.
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("tmpcheck")
    _advance(vm, app)
    assert Path(vm.projectPath).resolve().is_relative_to(tmp_projects.resolve())


def test_pretrained_tokenizer_path(app, patched):
    """Scratch flow with a pre-trained tokenizer calls load_pretrained_tokenizer
    (not train), and records source=pretrained in config."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = "pretok"
    vm.next()                                   # name -> branch
    vm.modeInput = "scratch"
    vm.next()                                   # -> dataset
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)                           # -> preprocess
    vm.preprocessMethods = ["normalize_whitespace"]
    _advance(vm, app)                           # -> tokenizer

    assert vm.currentStepId == "tokenizer"
    assert vm.tokenizerMode == "pretrained"     # the new default
    vm.baseTokenizerInput = "gpt2"
    assert vm.canAdvance                        # a picked pretrained tokenizer is valid
    _advance(vm, app)                           # -> architecture (downloads tokenizer)

    assert patched["load_pre"], "load_pretrained_tokenizer was not called"
    assert patched["load_pre"][-1]["model_name"] == "gpt2"
    assert not patched["train_tok"], "custom trainer should not run in pretrained mode"
    cfg = _read_config(vm)
    assert cfg["tokenizer"]["source"] == "pretrained"


def test_vram_estimate_moves_with_batch_size():
    """The memory estimate must grow with batch size (the old one was flat)."""
    from backend import estimates
    arch = {"vocab_size": 50257, "n_layers": 24, "d_model": 1024,
            "context_window": 1024}
    small = estimates.estimate_memory(arch, {"batch_size": 4})
    big = estimates.estimate_memory(arch, {"batch_size": 32})
    assert big["recommended_gpu_vram_gb"] > small["recommended_gpu_vram_gb"]
    assert big["activations_gb"] > small["activations_gb"]


# ---------------------------------------------------------------------------
# Precision (Phase 1: mixed precision) — options slot, config persistence,
# and the async hardware-capability probe fired on entering Hyperparameters.
# ---------------------------------------------------------------------------
def test_precision_options_slot(app, patched):
    vm = NewProjectVM()
    keys = {o["key"] for o in vm.precisionOptions()}
    assert keys == {"auto", "fp32", "fp16", "bf16"}


def test_precision_saved_to_config(app, patched):
    """Editing precision (as the QML dropdown's push() does) and finishing the
    scratch wizard must land the chosen value in config.json."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("precision_flow")
    _advance(vm, app)                          # -> branch
    vm.modeInput = "scratch"
    _advance(vm, app)                          # -> dataset
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)                          # -> preprocess
    vm.preprocessMethods = []
    _advance(vm, app)                          # -> tokenizer
    vm.tokenizerMode = "pretrained"
    vm.baseTokenizerInput = "gpt2"
    _advance(vm, app)                          # -> architecture
    _advance(vm, app)                          # -> hyperparameters
    assert vm.currentStepId == "hyperparameters"

    hp = vm.defaultHyperparameters("small")
    hp["precision"] = "fp16"
    vm.hyperparams = hp
    _advance(vm, app)                          # Finish

    cfg = _read_config(vm)
    assert cfg["hyperparameters"]["precision"] == "fp16"


def test_capabilities_probed_async_on_hyperparameters_step(app, patched):
    """capabilities starts empty and gets populated off the UI thread once the
    wizard reaches Hyperparameters — never call probe() synchronously here."""
    vm = NewProjectVM()
    vm.startNew()
    assert vm.capabilities == {}                # nothing probed yet
    vm.nameInput = _name("caps_flow")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm.tokenizerMode = "pretrained"
    vm.baseTokenizerInput = "gpt2"
    _advance(vm, app)
    _advance(vm, app)                          # -> hyperparameters
    assert vm.currentStepId == "hyperparameters"

    got = []
    vm.capabilitiesChanged.connect(lambda: got.append(dict(vm.capabilities)))
    vm._preview_hyperparameters()              # what QML's onCompleted triggers
    t0 = time.time()
    while not got and time.time() - t0 < 10:
        app.processEvents()
        time.sleep(0.005)
    assert got, "capabilitiesChanged never fired"
    assert "reason" in got[-1]                 # always present, empty when fine


# ---------------------------------------------------------------------------
# dataset_stats: row count reaches config.json AND defaultHyperparameters()
# ---------------------------------------------------------------------------
def test_dataset_stats_written_and_used_for_hyperparameter_defaults(app, patched, monkeypatch):
    """download_dataset's return value (previously discarded) must be counted
    and stored as dataset_stats.num_samples, and that number must actually
    change what defaultHyperparameters() returns — not just sit in the file."""

    class FakeSplit:
        def __len__(self):
            return 164

    class FakeDatasetDict:
        def keys(self):
            return ["train"]

        def __contains__(self, k):
            return k == "train"

        def __getitem__(self, k):
            return FakeSplit()

    def fake_download(self, dataset_name, config=None, project_path=None,
                       progress_callback=None, **kw):
        return FakeDatasetDict()

    monkeypatch.setattr(dc_mod.DatasetManager, "download_dataset", fake_download)

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("stats_flow")
    _advance(vm, app)                       # name -> branch
    vm.modeInput = "scratch"
    _advance(vm, app)                       # branch -> dataset
    vm.datasetInput = "openai/openai_humaneval"
    _advance(vm, app)                       # dataset -> preprocess

    cfg = _read_config(vm)
    assert cfg["dataset_stats"]["num_samples"] == 164

    import backend.hyperparameter_manager as hp_mod
    hp_164 = vm.defaultHyperparameters("small")
    hp_100k = hp_mod.get_default_hyperparameters("small", 100000)
    assert hp_164 != hp_100k, \
        "164-row dataset produced the same defaults as the 100000-row fallback"


def test_dataset_step_survives_uncountable_dataset_object(app, patched, monkeypatch):
    """A dataset object that blows up on len()/keys() must not crash the step —
    a row count is decoration on top of a successful download."""

    class Unruly:
        def keys(self):
            raise RuntimeError("no keys for you")

    def fake_download(self, dataset_name, config=None, project_path=None,
                       progress_callback=None, **kw):
        return Unruly()

    monkeypatch.setattr(dc_mod.DatasetManager, "download_dataset", fake_download)

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("stats_crash")
    _advance(vm, app)                       # name -> branch
    vm.modeInput = "scratch"
    _advance(vm, app)                       # branch -> dataset
    vm.datasetInput = "openai/openai_humaneval"
    _advance(vm, app)                       # dataset -> preprocess

    assert vm.currentStepId == "preprocess", vm.error
    cfg = _read_config(vm)
    assert cfg["dataset_name"] == "openai/openai_humaneval"
    assert "dataset_stats" not in cfg


# ---------------------------------------------------------------------------
# Context window: the model's ceiling, and "fit to my data"
# ---------------------------------------------------------------------------
def _fake_measurement(monkeypatch, **fields):
    """Plant a longest-example measurement without a real dataset+tokenizer."""
    import ui.bridge.new_project_vm as vm_mod
    payload = {"max_tokens": 900, "scanned": 100, "total_rows": 100,
               "capped": False}
    payload.update(fields)
    monkeypatch.setattr(vm_mod.context_window, "measure_max_tokens",
                        lambda *a, **k: dict(payload))
    return payload


def _finetune_to_hyperparameters(app, vm, model="org/hub-model"):
    """Walk a fine-tune project up to the Hyperparameters step."""
    vm.startNew()
    vm.nameInput = _name("ctxwin")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "alpaca"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm._model_search.searchModels("hub", False)
    _wait_not_busy(vm, app)
    vm.baseModelInput = model
    _advance(vm, app)
    assert vm.currentStepId == "hyperparameters", vm.error


def test_hub_model_persists_its_own_context_ceiling(app, patched, monkeypatch):
    """max_context is what bounds the Hyperparameters spinbox. Above it the
    model has no position to look up -- a crash, not a slow run -- so it has to
    survive into config.json instead of being computed and thrown away."""
    _fake_measurement(monkeypatch)
    vm = NewProjectVM()
    _finetune_to_hyperparameters(app, vm)
    mc = _read_config(vm)["model_config"]
    assert mc["max_context"] == 32768        # the model's real ceiling
    assert mc["context_window"] == 1024      # the starting value, not the ceiling


def test_pinned_gpt2_entries_carry_their_ceiling():
    """GPT-2's learned position table is 1024 at every size, so its default IS
    its ceiling -- but it must be stated, not inferred from context_window."""
    for key, entry in NewProjectVM.PRETRAINED_MODELS.items():
        assert entry["max_context"] == 1024, key


def test_fit_to_my_data_rounds_up_and_respects_the_ceiling(app, patched, monkeypatch):
    """The auto button picks the smallest window that cuts nothing off."""
    _fake_measurement(monkeypatch, max_tokens=900)
    vm = NewProjectVM()
    _finetune_to_hyperparameters(app, vm)

    vm.applyAutoHpContext()
    assert vm.hpContext == 1024              # 900 rounded up to a 128 multiple

    # A dataset longer than the model can ever see clamps to the ceiling.
    cfg = _read_config(vm)
    cfg["dataset_stats"]["max_token_length"] = {"max_tokens": 99999, "scanned": 1,
                                               "total_rows": 1, "capped": False}
    (Path(vm.projectPath) / "config.json").write_text(json.dumps(cfg))
    vm.applyAutoHpContext()
    assert vm.hpContext == 32768             # the model's ceiling, not 99999


def test_hyperparameters_step_writes_the_chosen_context_window(app, patched, monkeypatch):
    """The fine-tune branch's context window is owned by this step, so Next
    must patch model_config -- the Base model step only seeded it."""
    _fake_measurement(monkeypatch)
    vm = NewProjectVM()
    _finetune_to_hyperparameters(app, vm)
    assert _read_config(vm)["model_config"]["context_window"] == 1024

    vm.hpContext = 256
    _advance(vm, app)
    assert _read_config(vm)["model_config"]["context_window"] == 256


def test_hyperparameters_step_clamps_to_the_models_ceiling(app, patched, monkeypatch):
    """Even if the spinbox is somehow driven past the ceiling, the value that
    reaches disk cannot be."""
    _fake_measurement(monkeypatch)
    vm = NewProjectVM()
    _finetune_to_hyperparameters(app, vm)
    vm.hpContext = 999999
    _advance(vm, app)
    assert _read_config(vm)["model_config"]["context_window"] == 32768


def test_continuing_your_own_model_never_changes_its_context_window(app, patched,
                                                                   monkeypatch):
    """A `checkpoint` base loads its saved weights with strict=True into an
    embedding table whose size IS the context window. Changing it is a
    shape-mismatch crash on load, so this step must leave it alone even if
    hpContext holds something else."""
    _fake_measurement(monkeypatch)
    base_path = _finish_scratch_project_with_checkpoint(app, patched,
                                                        _name("ctxbase"))
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("ctxcont")
    _advance(vm, app)
    vm.modeInput = "finetune"
    _advance(vm, app)
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm.baseSourceInput = "checkpoint"
    vm.baseCheckpointInput = base_path
    _advance(vm, app)
    assert vm.currentStepId == "hyperparameters", vm.error

    inherited = _read_config(vm)["model_config"]["context_window"]
    assert inherited == 128                  # inherited from the base project
    # DOWNWARD is the direction that matters. A value above the inherited
    # window is stopped by the ceiling clamp anyway; a SMALLER one is not, so
    # only the base_source guard keeps it off disk. Test the case the clamp
    # cannot catch, or this passes with the guard deleted.
    vm.hpContext = 64                        # would be a crash on load if it landed
    _advance(vm, app)
    assert _read_config(vm)["model_config"]["context_window"] == inherited


def test_scratch_flow_records_the_longest_example(app, patched, monkeypatch):
    """Measured once, where the dataset and tokenizer are both finally settled
    -- the tokenizer step. Previews then just read it."""
    _fake_measurement(monkeypatch, max_tokens=640)
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("ctxscratch")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm.tokenizerMode = "pretrained"
    vm.baseTokenizerInput = "gpt2"
    _advance(vm, app)
    assert vm.currentStepId == "architecture", vm.error

    stats = _read_config(vm)["dataset_stats"]
    assert stats["max_token_length"]["max_tokens"] == 640
    # The row count written back on the dataset step must survive the merge.
    assert "num_samples" in stats

    vm.applyAutoArchContext()
    assert vm.archContext == 640             # already a multiple of 128


def test_revisiting_the_dataset_step_keeps_the_measurement(app, patched, monkeypatch):
    """Going back to Dataset and pressing Next again used to overwrite the whole
    dataset_stats dict, silently deleting max_token_length -- and with it the
    longest-example line on every later preview."""
    _fake_measurement(monkeypatch, max_tokens=640)
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("statskeep")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)
    vm.datasetInput = "wikitext-2"
    _advance(vm, app)
    vm.preprocessMethods = []
    _advance(vm, app)
    vm.tokenizerMode = "pretrained"
    vm.baseTokenizerInput = "gpt2"
    _advance(vm, app)
    assert _read_config(vm)["dataset_stats"]["max_token_length"]["max_tokens"] == 640

    vm.goToStep(2)                              # back to dataset
    assert vm.currentStepId == "dataset"
    _advance(vm, app)                           # same dataset, Next again
    stats = _read_config(vm)["dataset_stats"]
    assert stats["max_token_length"]["max_tokens"] == 640
    assert "num_samples" in stats

    # A DIFFERENT dataset must drop it -- the measurement is not transferable.
    vm.goToStep(2)
    vm.datasetInput = "tiny-shakespeare"
    _advance(vm, app)
    assert "max_token_length" not in _read_config(vm)["dataset_stats"]


def test_resume_restores_the_cleaning_choice(app, patched, tmp_projects):
    """preprocess_methods was saved but never restored, so the Preprocess step
    saw an empty list and re-applied its 'clean' preset over the user's pick.
    preprocessChosen is what tells QML 'clean nothing' from 'not asked yet'."""
    vm = NewProjectVM()
    assert vm.preprocessChosen is False

    pdir = tmp_projects / "projects" / _name("resumeprep")
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "config.json").write_text(json.dumps({
        "project_name": pdir.name, "build_mode": "scratch",
        "dataset_name": "wikitext-2",
        "preprocess_methods": ["lowercase"], "preprocess_regex": ""}))
    vm.resumeProject(str(pdir))
    assert list(vm.preprocessMethods) == ["lowercase"]
    assert vm.preprocessChosen is True

    # A deliberate "clean nothing" survives too.
    (pdir / "config.json").write_text(json.dumps({
        "project_name": pdir.name, "build_mode": "scratch",
        "dataset_name": "wikitext-2", "preprocess_methods": []}))
    vm.resumeProject(str(pdir))
    assert list(vm.preprocessMethods) == []
    assert vm.preprocessChosen is True


def test_previews_survive_a_project_with_no_measurement(app, patched, monkeypatch):
    """Projects created before this feature have no measurement, and a preview
    must never invent a number or crash the step."""
    import ui.bridge.new_project_vm as vm_mod
    monkeypatch.setattr(vm_mod.context_window, "measure_max_tokens",
                        lambda *a, **k: {"error": "Dataset not preprocessed yet."})
    vm = NewProjectVM()
    _finetune_to_hyperparameters(app, vm)

    vm.refreshPreview()
    labels = [ln["label"] for ln in vm.preview.get("lines", [])]
    assert "Longest example in your data" in labels

    # And with the key absent entirely (a genuinely older project).
    cfg = _read_config(vm)
    cfg.pop("dataset_stats", None)
    (Path(vm.projectPath) / "config.json").write_text(json.dumps(cfg))
    before = vm.hpContext
    vm.applyAutoHpContext()                  # no measurement -> no-op, no crash
    assert vm.hpContext == before
    vm.refreshPreview()
    labels = [ln["label"] for ln in vm.preview.get("lines", [])]
    assert "Longest example in your data" not in labels


def test_capped_scan_says_so(app, patched, monkeypatch):
    """A dataset bigger than the scan cap must not read as a guarantee."""
    _fake_measurement(monkeypatch, max_tokens=940, scanned=10000,
                      total_rows=52002, capped=True)
    vm = NewProjectVM()
    _finetune_to_hyperparameters(app, vm)
    vm.refreshPreview()
    line = next(ln for ln in vm.preview["lines"]
                if ln["label"] == "Longest example in your data")
    assert "940" in line["value"]


# ---------------------------------------------------------------------------
# Local datasets (spec §9 items 11-12) — pick(), the off-thread selection
# parse, and the identity/column-choice fields it feeds.
# ---------------------------------------------------------------------------
def _wait_pick(vm, app, timeout=10):
    t0 = time.time()
    while vm.busy and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def _wait_preview(vm, app, timeout=10):
    """The preview is its own off-thread job and does NOT set vm.busy, so
    _wait_pick returning is not enough — wait for the rows to land."""
    t0 = time.time()
    while (vm.preview.get("busy") or not vm.preview.get("lines")) \
            and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return [ln["value"] for ln in vm.preview.get("lines") or []]


def test_preview_follows_the_dataset_just_picked(app, patched, calls, tmp_path):
    """Picking a second folder must replace the first one's examples.

    refreshPreview() bails while _busy is set, and the selection parse holds
    _busy for its whole run — so every refresh fired during a pick was
    dropped, nothing re-fired when it finished, and the pane kept showing the
    PREVIOUS dataset's rows under the new one's summary line.
    """
    first = tmp_path / "first"
    first.mkdir()
    (first / "a.txt").write_text("Rows belonging to the very first folder.")
    second = tmp_path / "second"
    second.mkdir()
    (second / "b.txt").write_text("Rows belonging to the second folder only.")

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("preview_follows")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)

    vm.pick(str(first))
    _wait_pick(vm, app)
    assert any("very first folder" in v for v in _wait_preview(vm, app))

    vm.pick(str(second))
    # While the new parse runs, the old rows must already be gone.
    assert not vm.preview.get("lines")
    _wait_pick(vm, app)

    values = _wait_preview(vm, app)
    assert any("second folder only" in v for v in values)
    assert not any("very first folder" in v for v in values)


def test_pick_local_folder_populates_summary_and_columns(app, patched, calls, tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.txt").write_text("Hello there.\n\nSome more text here today.")
    (folder / "b.txt").write_text("Another note.\n\nWith a second paragraph.")

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("pick_folder")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)
    assert vm.currentStepId == "dataset"

    vm.pick(str(folder))
    assert vm.busy       # the parse runs off-thread — must not block the call
    _wait_pick(vm, app)

    assert vm.datasetSource == "local"
    assert vm.datasetPath == str(folder)
    assert vm.datasetNotices == []          # small, clean, UTF-8 -> nothing to say
    assert "2 files" in vm.datasetSummary and "examples" in vm.datasetSummary
    assert vm.canAdvance is True


def test_pick_refuses_a_folder_with_nothing_readable(app, patched, calls, tmp_path):
    folder = tmp_path / "empty_ish"
    folder.mkdir()
    (folder / "picture.png").write_bytes(b"\x89PNG\r\n")

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("pick_refuse")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)

    vm.pick(str(folder))
    _wait_pick(vm, app)

    assert vm.canAdvance is False
    assert vm.datasetNotices and vm.datasetNotices[0]["kind"] == "refusal"
    assert "BYLM can read" in vm.datasetNotices[0]["text"]


def test_local_pick_then_hub_pick_resets_identity(app, patched, calls, tmp_path):
    """Anti-drift regression (spec §3.1, §9 item 11): _next_dataset writes
    dataset_source/dataset_path/dataset_name as ONE dict every time, keyed off
    dataset_source — never off dataset_path being truthy. If a Hub pick only
    ever wrote dataset_name (the old, single-field behaviour), dataset_source
    and dataset_path would still read "local" / the old folder path here,
    and training would silently use the wrong data under the Hub's name."""
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.txt").write_text("Hello there.\n\nSome more text here today.")

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("identity")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)

    vm.pick(str(folder))
    _wait_pick(vm, app)
    assert vm.canAdvance, vm.datasetNotices
    _advance(vm, app)
    cfg = _read_config(vm)
    assert cfg["dataset_source"] == "local"
    assert cfg["dataset_path"] == str(folder)
    assert cfg["dataset_name"] == "notes"
    assert vm.currentStepId == "preprocess"

    vm.back()
    assert vm.currentStepId == "dataset"
    vm.datasetInput = "wikitext-2"           # a Hub pick, back on the same step
    _advance(vm, app)
    cfg = _read_config(vm)
    assert cfg["dataset_source"] == "hub"
    assert cfg["dataset_path"] == ""
    assert cfg["dataset_name"] == "wikitext-2"


def test_missing_dataset_source_reads_as_hub(app, patched, calls, tmp_path):
    """No migration needed: a project saved before local datasets existed has
    no dataset_source key at all, and must read as "hub" (spec §3.1)."""
    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("hub_default")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)
    cfg = _read_config(vm)
    cfg.pop("dataset_source", None)
    cfg["dataset_name"] = "wikitext-2"
    (Path(vm.projectPath) / "config.json").write_text(json.dumps(cfg))

    vm.resumeProject(vm.projectPath)
    assert vm.datasetSource == "hub"
    assert vm.datasetPath == ""


def test_supplied_column_choice_skips_the_guess(app, patched, calls, tmp_path):
    """A user-supplied dataset_columns choice is used exactly as given, never
    re-guessed, and the joined text it produces matches calling
    ensure_text_column with that same choice directly (spec §9 item 12)."""
    f = tmp_path / "rows.csv"
    f.write_text(
        "Alpha,Beta\n"
        "This is quite a long first column value,"
        "This is quite a long second column value\n",
        encoding="utf-8",
    )

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("col_choice")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)

    vm.pick(str(f))
    _wait_pick(vm, app)
    # Both columns are long enough that the guess would keep BOTH — proves the
    # override actually overrides, rather than coincidentally matching it.
    assert vm.datasetColumns.get("columns") == ["Alpha", "Beta"]

    override = {"mode": "plain", "columns": ["Alpha"]}
    vm.datasetColumns = override
    assert vm.datasetColumns == override
    _advance(vm, app)
    cfg = _read_config(vm)
    assert cfg["dataset_columns"] == override

    from backend.dataset_preprocessor import ensure_text_column
    from backend.local_dataset import load_local_dataset
    raw = load_local_dataset(str(f))
    expected = ensure_text_column(raw.dataset, override)
    assert list(expected["text"]) == ["This is quite a long first column value"]


def test_pick_accepts_a_file_url_and_still_unblocks_next(app, patched, calls, tmp_path):
    """A dialog or a drop delivers 'file:///C:/a/b', not 'C:\a\b'.

    The separators survived _strip_file_url, so _dataset_input kept forward
    slashes while the parse job stored str(Path(...)) with backslashes. The
    two never compared equal, _dataset_block_reason said "not ready" forever,
    and Next stayed disabled on a folder that had parsed perfectly. Every
    other test here passes a native path, which matched by luck — this is the
    one that fails if pick() stops normalising.
    """
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.txt").write_text("Hello there.\n\nSome more text here today.")

    vm = NewProjectVM()
    vm.startNew()
    vm.nameInput = _name("pick_url")
    _advance(vm, app)
    vm.modeInput = "scratch"
    _advance(vm, app)

    vm.pick("file:///" + str(folder).replace(os.sep, "/"))
    _wait_pick(vm, app)

    assert vm.datasetPath == str(folder)      # normalised to native separators
    assert vm.canAdvance is True              # the actual symptom
