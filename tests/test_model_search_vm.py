"""Unit tests for ModelSearchVM — the HuggingFace Hub model-search browser
extracted out of NewProjectVM so the Inference page can reuse it.

Run:  QT_QPA_PLATFORM=offscreen py -3.13 -m pytest tests/test_model_search_vm.py -v
"""

import os
import sys
import time
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

from ui.bridge.model_search_vm import ModelSearchVM  # noqa: E402


@pytest.fixture(scope="session")
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


PINNED = {
    "gpt2-small": {"name": "GPT-2 Small (124M)", "description": "small one"},
    "gpt2-medium": {"name": "GPT-2 Medium (355M)", "description": "medium one"},
}


@pytest.fixture
def calls():
    return {"search_models": []}


@pytest.fixture
def patched(monkeypatch, calls):
    """Fake backend.pretrained_manager.search_models, same shape used by
    test_new_project_vm.py — records calls, returns a couple of live rows."""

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

    fake_pm = types.ModuleType("backend.pretrained_manager")
    fake_pm.search_models = fake_search_models
    monkeypatch.setitem(sys.modules, "backend.pretrained_manager", fake_pm)
    return calls


def _wait_not_busy(vm, app, timeout=10):
    t0 = time.time()
    while vm.modelSearchBusy and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)


# ---------------------------------------------------------------------------
# searchModels/modelRows split — reading rows must never start a search
# ---------------------------------------------------------------------------
def test_model_rows_never_starts_a_search(app, patched, calls):
    vm = ModelSearchVM(pinned_catalog=PINNED)
    vm.searchModels("hub", False)
    _wait_not_busy(vm, app)
    before = len(calls["search_models"])

    for _ in range(5):
        rows = vm.modelRows(False)
        _wait_not_busy(vm, app)

    assert len(calls["search_models"]) == before, "modelRows must not hit the network"
    assert vm.modelSearchBusy is False
    assert "org/hub-model" in {r["id"] for r in rows}


def test_search_prepends_pinned_and_filters_unsupported(app, patched, calls):
    vm = ModelSearchVM(pinned_catalog=PINNED)
    vm.searchModels("hub", False)
    _wait_not_busy(vm, app)
    assert calls["search_models"] and calls["search_models"][-1]["query"] == "hub"

    rows = vm.searchModels("hub", False)
    ids = {r["id"] for r in rows}
    assert {"gpt2-small", "gpt2-medium"} <= ids
    assert "org/hub-model" in ids
    assert "org/unsupported-model" in ids

    hidden = vm.searchModels("hub", True)
    hidden_ids = {r["id"] for r in hidden}
    assert "org/unsupported-model" not in hidden_ids
    assert "org/hub-model" in hidden_ids
    assert "gpt2-small" in hidden_ids       # pinned models are always supported


# ---------------------------------------------------------------------------
# Paging: page size, filter-then-page order, clamp at both ends
# ---------------------------------------------------------------------------
def test_paging_filters_before_paging_and_clamps_at_both_ends(app):
    """25 per page, no page past the end, and filtering can't strand the view
    on a page that no longer exists. Uses fake rows directly — no network."""
    vm = ModelSearchVM(pinned_catalog=PINNED)
    vm._model_search_rows = [
        {"id": f"org/m{i}", "name": f"m{i}", "description": "", "downloads": 0,
         "likes": 0, "supported": (i % 3 != 0), "reason": "" if i % 3 else "nope"}
        for i in range(60)
    ]
    total = 60 + len(PINNED)

    assert len(vm.modelRows(False)) == vm.MODEL_PAGE_SIZE
    assert vm.modelPageCount(False) == -(-total // vm.MODEL_PAGE_SIZE)
    first_page = [r["id"] for r in vm.modelRows(False)]

    vm.setModelPage(1, False)
    assert [r["id"] for r in vm.modelRows(False)] != first_page

    # Past the end clamps to the last page, not an empty list.
    vm.setModelPage(999, False)
    assert vm.modelPage == vm.modelPageCount(False) - 1
    assert vm.modelRows(False), "the last page must not be empty"

    # Filtering shrinks the list; the view must slide back into range. Filtering
    # happens BEFORE paging, so the resulting page is full/gap-free, not stranded.
    vm.setModelPage(vm.modelPageCount(False) - 1, False)
    rows = vm.modelRows(True)
    assert rows, "hiding unsupported models must not leave a blank page"
    assert all(r["supported"] for r in rows)

    # Below the start clamps to page 0.
    vm.setModelPage(-5, False)
    assert vm.modelPage == 0


# ---------------------------------------------------------------------------
# Two instances must not share state — the whole point of the extraction
# ---------------------------------------------------------------------------
def test_two_instances_do_not_share_state(app, patched, calls):
    wizard_side = ModelSearchVM(pinned_catalog=PINNED)
    inference_side = ModelSearchVM()   # no pinned models, default

    wizard_side.searchModels("hub", False)
    _wait_not_busy(wizard_side, app)

    # The wizard's search populated ITS rows/catalog/busy state only.
    assert wizard_side.model_catalog
    assert not inference_side.model_catalog
    assert inference_side.modelSearchBusy is False
    assert inference_side.modelRows(False) == []   # no pinned, no search yet

    wizard_side.setModelPage(3, False)
    assert inference_side.modelPage == 0

    # And the reverse: a search on the Inference-side instance doesn't touch
    # the wizard's already-landed results.
    before = dict(wizard_side.model_catalog)
    inference_side.searchModels("other", False)
    _wait_not_busy(inference_side, app)
    assert wizard_side.model_catalog == before


def test_each_instance_asks_for_its_own_verdict(app, patched, calls):
    """Running a model only has to load it, so the Inference instance asks a
    laxer question than the wizard's. The flag lives on the instance because
    it never varies within a page."""
    wizard_side = ModelSearchVM(pinned_catalog=PINNED)
    wizard_side.searchModels("q", False)
    _wait_not_busy(wizard_side, app)
    assert calls["search_models"][-1]["for_training"] is True

    inference_side = ModelSearchVM(for_training=False)
    inference_side.searchModels("q", False)
    _wait_not_busy(inference_side, app)
    assert calls["search_models"][-1]["for_training"] is False
