"""NewProjectVM — ViewModel for the New Project wizard (MVVM).

ALL wizard logic lives here so it is unit-testable without a display. QML is a
thin view: it binds to the properties below and calls the @pyqtSlot methods.
This absorbs the per-step orchestration that used to live in main_window.py:

  * name validation + project creation (ProjectManager)
  * the early scratch/fine-tune branch (build_mode in config.json)
  * per-step config saves (auto-save on Next), mirroring the old dialogs
  * workflow gating (Project.workflow_state semantics)
  * heavy ops (dataset download, preprocessing, tokenizer training, pretrained
    tokenizer download) run OFF the UI thread and degrade gracefully.

Registered as the context property "newProjectVM".

Step order (from the QML Redesign Spec):
  scratch : Name -> Branch -> Dataset -> Preprocess -> Tokenizer -> Architecture -> Hyperparameters
  finetune: Name -> Branch -> Dataset -> Preprocess -> Base model -> Hyperparameters
"""

import shutil
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSlot, pyqtProperty, pyqtSignal

from backend.project_manager import ProjectManager
from backend.dataset_manager import DatasetManager
from backend import capabilities
from backend import estimates
from backend import local_dataset
from backend import dataset_choice
from backend import dataset_preprocessor
from backend import prepared_dataset
import backend.tokenizer_manager as tokenizer_manager
import backend.architecture_builder as architecture_builder
import backend.hyperparameter_manager as hyperparameter_manager
import backend.pretrained_manager as pretrained_manager
from backend import context_window
from backend.project import Project, has_usable_weights
from ui.bridge import wizard_rules, wizard_steps
from ui.bridge.project_draft import ProjectDraft
from ui.bridge.download_bus import DownloadBus
from ui.bridge.jobs import run_job, bus_progress
from ui.bridge.model_search_vm import ModelSearchVM


def _clip(text, limit):
    """Shorten preview text so one long row can't blow out the pane."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


class NewProjectVM(QObject):
    # ---- notify signals ---------------------------------------------------
    stepChanged = pyqtSignal()      # currentStep / currentStepId / isLastStep
    stepsChanged = pyqtSignal()     # steps / stepCount (mode reshapes the list)
    modeChanged = pyqtSignal()
    projectChanged = pyqtSignal()   # projectName / projectPath
    stateChanged = pyqtSignal()     # canAdvance
    busyChanged = pyqtSignal()
    statusChanged = pyqtSignal()
    errorChanged = pyqtSignal()
    inputsChanged = pyqtSignal()
    datasetParseChanged = pyqtSignal()  # local-dataset selection parse landed/failed
    previewChanged = pyqtSignal()   # the live preview payload for the current step
    capabilitiesChanged = pyqtSignal()  # hardware probe result (fetched async)
    finished = pyqtSignal(str)      # emitted on Finish -> project path (open Dashboard)

    # ---- step ordering ----------------------------------------------------
    # Step id/title/QML-file/on-disk-done table lives in wizard_steps.py, the
    # single source shared with ProjectsModel and NewProject.qml. Before a
    # branch is chosen we still show a THIRD dot standing for "the rest of
    # the setup" (wizard_steps.INITIAL_STEPS) — picking scratch/finetune
    # swaps this list for the real one, so that single dot visibly unfolds
    # into the branch's actual steps. It is never navigable: _next_branch
    # commits the mode (expanding the list) before advancing, so the step
    # index never lands on "configure".

    # Pretrained base models for the fine-tune branch (ported from the old
    # ModelConfigDialog). `tokenizer_model` = HF id used to fetch the matching
    # tokenizer so the fine-tune project is trainable without a tokenizer step.
    PRETRAINED_MODELS = {
        "gpt2-small": {
            "name": "GPT-2 Small (124M)", "type": "gpt2", "size_variant": "small",
            "vocab_size": 50257, "n_layers": 12, "d_model": 768, "n_heads": 12,
            "context_window": 1024, "max_context": 1024,
            "tokenizer_model": "gpt2", "hf_model_id": "gpt2",
            "description": "A model someone else already trained on a huge amount "
                           "of text — you fine-tune it on yours. About 500 MB to "
                           "download.",
        },
        "gpt2-medium": {
            "name": "GPT-2 Medium (355M)", "type": "gpt2", "size_variant": "medium",
            "vocab_size": 50257, "n_layers": 24, "d_model": 1024, "n_heads": 16,
            "context_window": 1024, "max_context": 1024,
            "tokenizer_model": "gpt2",
            "hf_model_id": "gpt2-medium",
            "description": "A model someone else already trained on a huge amount "
                           "of text — you fine-tune it on yours. About 1.4 GB to "
                           "download.",
        },
        "gpt2-large": {
            "name": "GPT-2 Large (774M)", "type": "gpt2", "size_variant": "large",
            "vocab_size": 50257, "n_layers": 36, "d_model": 1280, "n_heads": 20,
            "context_window": 1024, "max_context": 1024,
            "tokenizer_model": "gpt2",
            "hf_model_id": "gpt2-large",
            "description": "A model someone else already trained on a huge amount "
                           "of text — you fine-tune it on yours. About 3 GB to "
                           "download.",
        },
    }

    # Architecture size presets for the scratch branch (Architecture step).
    ARCH_TEMPLATES = {
        "custom-small": {"name": "Small (~30M)", "n_layers": 6, "d_model": 512,
                          "n_heads": 8, "context_window": 512},
        "custom-medium": {"name": "Medium (~100M)", "n_layers": 12, "d_model": 768,
                           "n_heads": 12, "context_window": 1024},
        "custom-large": {"name": "Large (~300M)", "n_layers": 24, "d_model": 1024,
                          "n_heads": 16, "context_window": 2048},
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._project = ProjectManager()
        self._datasets = DatasetManager()

        self._worker = None
        self._on_success = None
        # Every in-flight worker thread lives in self._threads, created
        # lazily by jobs.run_job (see jobs.py for the lifetime rule). Never
        # reset in _reset_state: clearing it on startNew/resumeProject would
        # free threads that are still running.
        # Hardware probe result — machine-wide, not per-project, so it lives
        # here rather than in _reset_state. Fetched once, off the UI thread
        # (torch.cuda.is_bf16_supported() initialises a CUDA context, ~1-2s).
        self._capabilities = {}
        self._capabilities_requested = False
        # Live HF Hub model search — also machine/session-wide, not per-project.
        # ModelSearchVM owns the search/paging; this wizard's instance is pinned
        # to the 3 built-in models and is registered for QML as the context
        # property "wizardModelSearch" (main.py), separate from Inference's own
        # unpinned "modelSearch". `model_catalog` (on that instance) accumulates
        # every row ever seen (by repo id) so the Model step's rule and its
        # preview can look one up long after the search that found it.
        # `_model_arch_cache` holds the per-model config fetched by selectModel() —
        # not part of the search browser, stays here.
        self._model_search = ModelSearchVM(pinned_catalog=self.PRETRAINED_MODELS,
                                           parent=self)
        self._model_search.errorChanged.connect(
            lambda: self._set_error(self._model_search.error))
        self._model_arch_cache = {}        # repo_id -> resolved architecture dict
        self._reset_state()

    def _reset_state(self, draft=None):
        """Point the VM at a fresh (or freshly loaded) draft and clear the
        transient UI state. Every wizard INPUT lives on the draft — see
        project_draft.py for the field list and their defaults."""
        self._draft = draft if draft is not None else ProjectDraft()
        self._step = 0
        self._busy = False
        self._status = ""
        self._error = ""
        # Live preview for the current step (see refreshPreview).
        self._preview = {"kind": "", "busy": False, "error": "", "lines": [],
                         "before": "", "after": "", "note": ""}
        # Rising counter so a slow preview can't overwrite a newer one, and the
        # key whose preview is already shown/in-flight (avoids reloading the
        # same dataset for every click + step change).
        self._preview_token = 0
        self._preview_key = None

    # ======================================================================
    # Lifecycle
    # ======================================================================
    @pyqtSlot()
    def startNew(self):
        """Reset the wizard for a brand-new project (called when the page opens)."""
        self._reset_state()
        self.modeChanged.emit()
        self.stepsChanged.emit()
        self.stepChanged.emit()
        self.projectChanged.emit()
        self.busyChanged.emit()
        self.statusChanged.emit()
        self.errorChanged.emit()
        self.inputsChanged.emit()
        self.stateChanged.emit()

    @pyqtSlot(str)
    def resumeProject(self, path):
        """Reopen a half-configured project in the wizard.

        Loads its config.json, sets the mode from build_mode, restores the inputs
        that gating/validation read, and positions on the FIRST incomplete step
        (reusing the existing step machinery). Called by AppController.launchProject
        when a project is not yet fully configured.
        """
        self._reset_state(ProjectDraft.load(path))
        self._step = self._first_incomplete_step()

        self.modeChanged.emit()
        self.stepsChanged.emit()
        self.stepChanged.emit()
        self.projectChanged.emit()
        self.busyChanged.emit()
        self.statusChanged.emit()
        self.errorChanged.emit()
        self.inputsChanged.emit()
        self.stateChanged.emit()

    def _first_incomplete_step(self):
        """Index of the first step in the current mode's list that is not yet
        done. If every step is done, land on the last step (so Finish is one
        press away)."""
        ids = self._step_ids()
        state = self._draft.workflow_state()
        for i, sid in enumerate(ids):
            if not self._step_done(sid, state):
                return i
        return max(0, len(ids) - 1)

    def _step_done(self, sid, state):
        """Whether a wizard step has already been satisfied on disk.

        "name"/"branch" depend on VM state (a created project / a committed
        mode), not the state dict, so they stay explicit here; every other
        step's completion is read from the shared wizard_steps table.
        """
        if sid == "name":
            return bool(self._draft.project_path)
        if sid == "branch":
            return self._draft.mode in ("scratch", "finetune")
        return wizard_steps.is_done(sid, state)

    # ======================================================================
    # Read-only state properties
    # ======================================================================
    def _step_ids(self):
        return wizard_steps.step_ids(self._draft.mode)

    @pyqtProperty(int, notify=stepChanged)
    def currentStep(self):
        return self._step

    @pyqtProperty(str, notify=stepChanged)
    def currentStepId(self):
        ids = self._step_ids()
        return ids[self._step] if 0 <= self._step < len(ids) else ""

    @pyqtProperty("QVariantList", notify=stepsChanged)
    def steps(self):
        return [wizard_steps.title_for(self._draft.mode, s) for s in self._step_ids()]

    @pyqtSlot(str, result=str)
    def stepQmlFile(self, step_id):
        """QML file for a step id, e.g. "wizard/DatasetStep.qml" (NewProject.qml's
        Loader source). Empty string for an id with no view (e.g. "configure",
        the never-navigated placeholder before a branch is chosen)."""
        return wizard_steps.qml_for(step_id)

    @pyqtProperty(int, notify=stepsChanged)
    def stepCount(self):
        return len(self._step_ids())

    @pyqtProperty(bool, notify=stepChanged)
    def isLastStep(self):
        return self._step >= len(self._step_ids()) - 1

    @pyqtProperty(str, notify=modeChanged)
    def mode(self):
        return self._draft.mode

    @pyqtProperty(str, notify=projectChanged)
    def projectName(self):
        return self._draft.project_name

    @pyqtProperty(str, notify=projectChanged)
    def projectPath(self):
        return self._draft.project_path

    @pyqtProperty(bool, notify=busyChanged)
    def busy(self):
        return self._busy

    @pyqtProperty(str, notify=statusChanged)
    def status(self):
        return self._status

    @pyqtProperty(str, notify=errorChanged)
    def error(self):
        return self._error

    def _blocking_reason(self, sid):
        """Why Next can't be pressed on `sid`, or None. ONE rule per step, from
        the wizard_steps table — `canAdvance` asks it for a bool, `next()` asks
        it for the message to show. See wizard_rules.py."""
        step = wizard_steps.by_id(sid)
        if step is None:
            return "Nothing to do here."
        return step.validate(self._draft, self._rule_state())

    def _rule_state(self):
        """The facts the rules need beyond the draft. The two expensive ones
        are lazy: canAdvance runs on every keystroke, but only the Model step
        ever globs every project folder."""
        return wizard_rules.lazy_state(
            self._draft.workflow_state(),
            pretrained_models=lambda: self.PRETRAINED_MODELS,
            model_catalog=lambda: self._model_search.model_catalog,
            vocab_size=lambda: self._draft.vocab_size_on_disk(),
            own_models=lambda: {p["path"] for p in self.ownModels()},
        )

    @pyqtProperty(bool, notify=stateChanged)
    def canAdvance(self):
        """Whether it is valid to press Next on the CURRENT step."""
        if self._busy:
            return False
        return self._blocking_reason(self.currentStepId) is None

    @pyqtProperty(int, notify=stateChanged)
    def maxReachableStep(self):
        """Furthest step the user may move to (current + 1 iff current is valid)."""
        return self._step + (
            1 if self._blocking_reason(self.currentStepId) is None else 0)

    # ======================================================================
    # Writable input properties (bound from QML form fields)
    # ======================================================================
    def _mk_input_changed(self):
        self.inputsChanged.emit()
        self.stateChanged.emit()

    @pyqtProperty(str, notify=inputsChanged)
    def nameInput(self):
        return self._draft.name_input

    @nameInput.setter
    def nameInput(self, v):
        if v != self._draft.name_input:
            self._draft.name_input = v
            self._mk_input_changed()

    @pyqtProperty(str, notify=inputsChanged)
    def modeInput(self):
        return self._draft.mode_input

    @modeInput.setter
    def modeInput(self, v):
        if v != self._draft.mode_input:
            self._draft.mode_input = v
            self._mk_input_changed()

    @pyqtProperty(str, notify=inputsChanged)
    def datasetInput(self):
        return self._draft.dataset_input

    @datasetInput.setter
    def datasetInput(self, v):
        """Hub/catalog selection — the QML side of the OTHER source toggle.
        Always resets to "hub": setting this directly is how QML picks a Hub
        dataset, distinct from pick() (the local file/folder entry point), so
        it must be able to override a prior local selection (spec §3.1)."""
        v = str(v)
        changed = v != self._draft.dataset_input or self._draft.dataset_source != "hub"
        self._draft.dataset_input = v
        self._draft.dataset_source = "hub"
        self._draft.local_parse = None
        self._draft.local_parse_error = ""
        if changed:
            self._draft.dataset_columns = None
        if changed:
            self._mk_input_changed()

    @pyqtSlot(str)
    def pick(self, path):
        """One entry point for the file dialog, the folder dialog and a
        drag-and-drop URL — the type check (spec §5.2) lives here, once, so
        QML never has to know the difference. `path` may arrive as a
        file:// URL (drops deliver those); a bare path passes through as-is.
        """
        # str(Path(...)) normalises separators to the platform's own. Without
        # it a dialog/drop URL keeps its forward slashes ('C:/Users/...') while
        # the parse job stores str(Path(...)) ('C:\\Users\\...'), the two never
        # compare equal, and _dataset_block_reason reports "not ready" forever
        # — a successfully parsed folder that Next refuses to advance from.
        # Typed/native paths matched by luck, which is why only the GUI showed it.
        path = str(Path(self._strip_file_url(path)))
        self._draft.dataset_source = "local"
        if path != self._draft.dataset_input:
            # A tick belongs to the dataset it was made on. Carried to the
            # next pick it names a column the new one hasn't got, and every
            # Next from then on dies inside ensure_text_column — on a dataset
            # whose own picker was never even shown.
            self._draft.dataset_columns = None
        self._draft.dataset_input = path
        self._draft.local_parse = None
        self._draft.local_parse_error = ""
        self._mk_input_changed()
        self._start_local_parse(Path(path))

    @staticmethod
    def _strip_file_url(path):
        if not path.startswith("file://"):
            return path
        path = path[len("file://"):]
        # file:///C:/Users/... -> stripping the scheme alone leaves a leading
        # slash in front of the drive letter on Windows.
        if len(path) > 2 and path[0] == "/" and path[2] == ":":
            path = path[1:]
        return path

    @pyqtSlot()
    def reReadDataset(self):
        """The "Re-read" relabel of "Re-download" (spec §5.3) — there's no
        cache, so this just re-runs the same parse (a typo fixed, files added)."""
        if self._draft.dataset_source == "local" and self._draft.dataset_input:
            self._start_local_parse(Path(self._draft.dataset_input))

    def _start_local_parse(self, path):
        """The off-thread selection parse (spec §3.4/§5.4): validates the pick,
        and produces the summary line, notices, encoding report and column
        guess — all read off the SAME parse, never a second pass per click."""
        self._busy = True
        self.busyChanged.emit()
        self.stateChanged.emit()
        bus = DownloadBus.shared()
        bus.set_verb("Reading")
        # Drop the previous dataset's rows the moment a new parse starts.
        # refreshPreview() bails out while _busy is set, so anything left on
        # screen here would sit there for the whole read, looking like the
        # examples for the folder just picked.
        self._preview_key = None
        self._set_preview(kind="dataset", busy=True, note="Reading the files…")

        def work():
            return local_dataset.load_local_dataset(
                str(path), progress=bus_progress("local_dataset"))

        def done(ok, message, result):
            self._busy = False
            if ok:
                self._draft.local_parse = {"path": str(path), "result": result}
                self._draft.local_parse_error = ""
            else:
                cancelled = "DownloadCancelled" in message
                if cancelled:
                    self._emit_status("Cancelled.")
                # Cancel/a failed re-read leaves a prior successful parse of
                # THIS path exactly as it was (spec: "Cancel leaves the step
                # exactly as it was") — only clear on a first failed attempt.
                if not (self._draft.local_parse
                        and self._draft.local_parse.get("path") == str(path)):
                    self._draft.local_parse = None
                    self._draft.local_parse_error = "" if cancelled else (
                        message.split(": ", 1)[-1])
            self.busyChanged.emit()
            self.stateChanged.emit()
            self.datasetParseChanged.emit()
            # The parse is what the preview needs, and every refresh fired
            # while it ran was dropped by the _busy guard — so ask for one
            # now, or the pane keeps whatever the last dataset left in it.
            # Every local entry point (pick, drop, browse, Re-read) lands
            # here, which is why this is the one place it belongs.
            self.refreshPreview()

        run_job(self, work, done)

    @pyqtProperty(str, notify=inputsChanged)
    def datasetSource(self):
        return self._draft.dataset_source or "hub"

    @pyqtProperty(str, notify=inputsChanged)
    def datasetPath(self):
        return self._draft.dataset_input if self._draft.dataset_source == "local" else ""

    @pyqtProperty(bool, notify=inputsChanged)
    def datasetIsDir(self):
        """Whether the current local pick is a folder — the ONE place file
        vs. folder is stated (spec §5.3's chip icon, 📁/📄)."""
        p = self._draft.dataset_input
        return bool(p) and self._draft.dataset_source == "local" and Path(p).is_dir()

    # The local-parse derivations live on the draft (project_draft.py) so the
    # wizard rules can reach them without a VM; these are the QML-side views.
    def _parse_result(self):
        return self._draft.parse_result()

    def _guessed_columns(self):
        return self._draft.guessed_columns()

    @pyqtProperty("QVariantMap", notify=datasetParseChanged)
    def datasetColumns(self):
        """The choice dict — exactly what guess_columns returns and
        config.json's dataset_columns holds, no third format (spec §4.1)."""
        if self._draft.dataset_columns is not None:
            return dict(self._draft.dataset_columns)
        return self._guessed_columns()

    @datasetColumns.setter
    def datasetColumns(self, v):
        self._draft.dataset_columns = dict(v) if v else None
        self.datasetParseChanged.emit()

    @pyqtSlot(result="QVariantList")
    @pyqtSlot("QVariantMap", result="QVariantList")
    def columnOptions(self, hub_details=None):
        """Spec §4.2's checkbox-list source: one row per real column —
        {name, sample, ticked} — sample is that column's first non-empty
        value, ticked follows the current override or, absent one, the
        guess. Local reads off the parse pick() already ran; Hub reads off
        `hub_details` (QML's own datasetSearch.details — a sibling
        ViewModel this one doesn't own, so the caller hands over the one
        dict it needs) and its /first-rows sample_values (spec §4.5),
        degrading to no samples exactly as the backend already does.
        """
        if self._draft.dataset_source == "local":
            columns, samples = dataset_choice.local_columns(self._parse_result())
            default_choice = self._guessed_columns()
        else:
            d = hub_details or {}
            text_cols = list(d.get("text_columns") or [])
            columns = text_cols or list(d.get("columns") or [])
            samples = dict(d.get("sample_values") or {})
            default_choice = (dataset_choice.guess_from_names(text_cols, samples)
                              if text_cols else {})
        choice = self._draft.dataset_columns
        if choice is None:
            choice = default_choice
        return dataset_choice.column_options(columns, samples, choice)

    @pyqtSlot(str, "QVariantList", str, str, str)
    def applyColumnChoice(self, mode, columns, prompt, context, answer):
        """The picker's raw UI state, turned into the one choice format
        (spec §4.1) by the backend rather than by QML's JavaScript."""
        self.datasetColumns = dataset_choice.build_choice(
            mode, columns, prompt, context, answer)

    @pyqtProperty(str, notify=inputsChanged)
    def preprocessRegex(self):
        return self._draft.preprocess_regex

    @preprocessRegex.setter
    def preprocessRegex(self, v):
        v = str(v or "")
        if v != self._draft.preprocess_regex:
            self._draft.preprocess_regex = v
            self._mk_input_changed()

    @pyqtSlot(str, result=str)
    def validateRegex(self, pattern):
        """Empty string = valid (used both for "no error" and "field empty").
        A slot so QML can call it on every keystroke (spec §1/§6.4)."""
        return wizard_rules.regex_error(pattern)

    @pyqtProperty(str, notify=datasetParseChanged)
    def datasetSummary(self):
        return dataset_choice.summary_line(self._parse_result())

    @pyqtProperty("QVariantList", notify=datasetParseChanged)
    def datasetNotices(self):
        return dataset_choice.notices(
            self._parse_result(),
            error=self._draft.local_parse_error,
            path=self._draft.local_parse["path"] if self._draft.local_parse else "",
            choice=self.datasetColumns,
            methods=self._draft.preprocess_methods)

    @pyqtProperty("QVariantList", notify=inputsChanged)
    def preprocessMethods(self):
        return list(self._draft.preprocess_methods)

    @preprocessMethods.setter
    def preprocessMethods(self, v):
        self._draft.preprocess_methods = list(v or [])
        self._draft.preprocess_chosen = True
        self._mk_input_changed()

    @pyqtProperty(bool, notify=inputsChanged)
    def preprocessChosen(self):
        """True once the user (or a resume) has settled the cleaning options.
        The Preprocess step seeds its "clean" preset only when this is False --
        an empty preprocessMethods can also mean "clean nothing"."""
        return self._draft.preprocess_chosen

    @pyqtProperty(str, notify=inputsChanged)
    def tokenizerType(self):
        return self._draft.tokenizer_type

    @tokenizerType.setter
    def tokenizerType(self, v):
        if v != self._draft.tokenizer_type:
            self._draft.tokenizer_type = v
            self._mk_input_changed()

    @pyqtProperty(int, notify=inputsChanged)
    def vocabSize(self):
        return self._draft.vocab_size

    @vocabSize.setter
    def vocabSize(self, v):
        if v != self._draft.vocab_size:
            self._draft.vocab_size = int(v)
            self._mk_input_changed()

    @pyqtProperty(str, notify=inputsChanged)
    def tokenizerMode(self):
        return self._draft.tokenizer_mode

    @tokenizerMode.setter
    def tokenizerMode(self, v):
        v = str(v)
        if v != self._draft.tokenizer_mode:
            self._draft.tokenizer_mode = v
            self._mk_input_changed()

    @pyqtProperty(str, notify=inputsChanged)
    def baseTokenizerInput(self):
        return self._draft.base_tokenizer

    @baseTokenizerInput.setter
    def baseTokenizerInput(self, v):
        v = str(v)
        if v != self._draft.base_tokenizer:
            self._draft.base_tokenizer = v
            self._mk_input_changed()

    @pyqtProperty(int, notify=inputsChanged)
    def archLayers(self):
        return self._draft.arch_layers

    @archLayers.setter
    def archLayers(self, v):
        self._draft.arch_layers = int(v); self._mk_input_changed()

    @pyqtProperty(int, notify=inputsChanged)
    def archDModel(self):
        return self._draft.arch_dmodel

    @archDModel.setter
    def archDModel(self, v):
        self._draft.arch_dmodel = int(v); self._mk_input_changed()

    @pyqtProperty(int, notify=inputsChanged)
    def archHeads(self):
        return self._draft.arch_heads

    @archHeads.setter
    def archHeads(self, v):
        self._draft.arch_heads = int(v); self._mk_input_changed()

    @pyqtProperty(int, notify=inputsChanged)
    def archContext(self):
        return self._draft.arch_context

    @archContext.setter
    def archContext(self, v):
        self._draft.arch_context = int(v); self._mk_input_changed()

    @pyqtProperty(int, notify=inputsChanged)
    def hpContext(self):
        """Fine-tune's context window. Falls back to whatever the Base model
        step wrote, so the spinbox opens on the real current value."""
        if self._draft.hp_context:
            return self._draft.hp_context
        return int(self._config().get("model_config", {}).get(
            "context_window", 1024) or 1024)

    @hpContext.setter
    def hpContext(self, v):
        self._draft.hp_context = int(v); self._mk_input_changed()

    @pyqtProperty("QVariantMap", notify=inputsChanged)
    def modelConfig(self):
        """The saved model_config, for QML that has to branch on the base
        source or respect the model's own context ceiling."""
        return dict(self._config().get("model_config", {}) or {})

    @pyqtProperty(str, notify=inputsChanged)
    def baseModelInput(self):
        return self._draft.base_model

    @baseModelInput.setter
    def baseModelInput(self, v):
        if v != self._draft.base_model:
            self._draft.base_model = v
            self._mk_input_changed()

    @pyqtProperty(str, notify=inputsChanged)
    def baseSourceInput(self):
        return self._draft.base_source

    @baseSourceInput.setter
    def baseSourceInput(self, v):
        v = str(v)
        if v != self._draft.base_source:
            self._draft.base_source = v
            self._mk_input_changed()

    @pyqtProperty(str, notify=inputsChanged)
    def baseCheckpointInput(self):
        return self._draft.base_checkpoint

    @baseCheckpointInput.setter
    def baseCheckpointInput(self, v):
        v = str(v)
        if v != self._draft.base_checkpoint:
            self._draft.base_checkpoint = v
            self._mk_input_changed()

    @pyqtProperty("QVariantMap", notify=inputsChanged)
    def hyperparams(self):
        return dict(self._draft.hyperparams)

    @hyperparams.setter
    def hyperparams(self, v):
        self._draft.hyperparams = dict(v or {})
        self._mk_input_changed()

    # ======================================================================
    # Data slots for QML forms
    # ======================================================================
    @pyqtSlot(str, result=bool)
    def validateName(self, name):
        ok, msg = self._project.validate_project_name(name)
        if ok:
            self._set_error("")
        else:
            self._set_error(msg)
        return ok

    @pyqtSlot(result="QVariantList")
    def datasets(self):
        out = []
        try:
            for key, info in self._datasets.get_available_datasets().items():
                out.append({
                    "key": key,
                    "name": info.get("name", key),
                    "size": info.get("size", ""),
                    "samples": info.get("samples", ""),
                    "description": info.get("description", ""),
                    "best_for": info.get("best_for", ""),
                })
        except Exception as e:
            self._set_error(str(e))
        return out

    @pyqtSlot(result="QVariantList")
    def preprocessOptions(self):
        try:
            return list(dataset_preprocessor.get_preprocessing_options())
        except Exception:
            return []

    @pyqtSlot(result="QVariantList")
    def tokenizerTypes(self):
        out = []
        for key, info in tokenizer_manager.get_available_tokenizer_types().items():
            out.append({
                "key": key, "name": info["name"],
                "description": info["description"],
                "recommended_vocab": info["recommended_vocab"],
            })
        return out

    @pyqtSlot(result="QVariantList")
    def pretrainedTokenizers(self):
        """Ready-made tokenizers (GPT-2, BERT, …) the user can pick instead of
        training their own. Backed by the existing tokenizer_manager catalog."""
        try:
            return [dict(key=k, **v)
                    for k, v in tokenizer_manager.get_available_pretrained().items()]
        except Exception:
            return []

    @pyqtSlot(result="QVariantList")
    def architectureTemplates(self):
        return [dict(key=k, **v) for k, v in self.ARCH_TEMPLATES.items()]

    @pyqtSlot(str)
    def applyArchTemplate(self, key):
        cfg = self.ARCH_TEMPLATES.get(key)
        if not cfg:
            return
        self._draft.arch_layers = cfg["n_layers"]
        self._draft.arch_dmodel = cfg["d_model"]
        self._draft.arch_heads = cfg["n_heads"]
        self._draft.arch_context = cfg["context_window"]
        self._mk_input_changed()

    # ----------------------------------------------------------------------
    # Context window: "fit to my data"
    # ----------------------------------------------------------------------
    def _token_stats(self):
        """The cached longest-example measurement, or {} if it was never taken.

        Written once by whichever Next handler finalises the dataset+tokenizer
        pair (see _measure_token_lengths). Reading it here is a plain dict
        lookup — previews must stay cheap and must never write config.
        """
        stats = self._config().get("dataset_stats", {}) or {}
        return stats.get("max_token_length", {}) or {}

    def _auto_context(self, max_context=None):
        """The smallest window that cuts nothing off, or 0 if unmeasured."""
        stats = self._token_stats()
        if not stats.get("max_tokens"):
            return 0
        return context_window.suggest_window(
            int(stats["max_tokens"]), max_context)["value"]

    @pyqtSlot()
    def applyAutoArchContext(self):
        """Scratch: nothing caps the window but memory, so there is no ceiling
        to pass — the estimate on this same step is what warns the user."""
        value = self._auto_context()
        if value:
            self._draft.arch_context = value
            self._mk_input_changed()

    @pyqtSlot()
    def applyAutoHpContext(self):
        """Fine-tune: the base model's own position table is a hard ceiling —
        past it the model has no position to look up, which is a crash, not a
        slow run. suggest_window clamps and reports that it had to.
        """
        mc = self._config().get("model_config", {}) or {}
        value = self._auto_context(mc.get("max_context"))
        if value:
            self._draft.hp_context = value
            self._mk_input_changed()

    def _longest_example_line(self):
        """The preview row telling the user how long their longest example is.

        Returns None when the measurement is missing (an older project, or a
        step reached before it was taken) — a preview never invents a number.
        """
        stats = self._token_stats()
        if stats.get("error"):
            return {"label": "Longest example in your data", "value": stats["error"]}
        if not stats.get("max_tokens"):
            return None
        value = f"about {int(stats['max_tokens']):,} tokens"
        if stats.get("capped"):
            value += (f" (measured on the first {int(stats['scanned']):,} "
                      f"of {int(stats['total_rows']):,})")
        return {"label": "Longest example in your data", "value": value}

    def _stats_update(self, lengths):
        """A config update that adds the measurement WITHOUT dropping
        num_samples, which _next_dataset wrote into the same dict earlier."""
        if not lengths:
            return {}
        stats = dict(self._config().get("dataset_stats", {}) or {})
        stats["max_token_length"] = lengths
        return {"dataset_stats": stats}

    _DATASET_IDENTITY = ("dataset_source", "dataset_name", "dataset_path",
                         "dataset_columns")

    def _add_dataset_stats(self, updates, n):
        """Put dataset_stats into a Dataset-step Next's config `updates`.

        Writing `{"num_samples": n}` flat would drop max_token_length, which
        _stats_update measured later into the SAME dict -- revisit the Dataset
        step and the longest-example line silently vanishes from every later
        preview. The measurement belongs to one dataset, though, so it survives
        only while the dataset's identity is unchanged.
        """
        if n is None:
            return
        stats = {"num_samples": n}
        cfg = self._config()
        old = (cfg.get("dataset_stats") or {}).get("max_token_length")
        same = all(updates.get(k, cfg.get(k)) == cfg.get(k)
                   for k in self._DATASET_IDENTITY)
        if old and same:
            stats["max_token_length"] = old
        updates["dataset_stats"] = stats

    def _measure_token_lengths(self):
        """Measure the longest example, for a Next handler's off-thread work().

        Runs where the dataset and the tokenizer are BOTH finally settled --
        after the tokenizer step (scratch) or the base model step (fine-tune).
        Never raises: measure_max_tokens reports failure as {'error': ...}, and
        an unmeasured project simply shows no readout.
        """
        self._emit_status("Checking how long your examples are...")
        return context_window.measure_max_tokens(self._draft.project_path)

    @pyqtSlot(result="QVariantList")
    def pretrainedModels(self):
        return [dict(key=k, **v) for k, v in self.PRETRAINED_MODELS.items()]

    @pyqtSlot(str)
    def selectModel(self, repo_id):
        """User picked a Hub search result — fetch just its config (not the
        weights) so the preview can show real numbers before Next downloads
        anything. Off the UI thread; feeds the same `preview` channel every
        other step uses, with kind="model"."""
        self.baseModelInput = repo_id
        if repo_id in self.PRETRAINED_MODELS or repo_id in self._model_arch_cache:
            self.refreshPreview()
            return

        def work():
            # resolve_architecture() needs an already-downloaded snapshot
            # (the full weights) — far too heavy just to show a preview. A
            # bare AutoConfig fetch pulls only config.json.
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(repo_id)
            return {
                "vocab_size": getattr(cfg, "vocab_size", None),
                "n_layers": (getattr(cfg, "num_hidden_layers", None)
                             or getattr(cfg, "n_layer", None)),
                "d_model": (getattr(cfg, "hidden_size", None)
                            or getattr(cfg, "n_embd", None)),
                "n_heads": (getattr(cfg, "num_attention_heads", None)
                            or getattr(cfg, "n_head", None)),
                "max_context": (getattr(cfg, "max_position_embeddings", None)
                                or getattr(cfg, "n_positions", None)),
            }

        def show(arch):
            self._model_arch_cache[repo_id] = arch
            self._preview_model()

        self._preview_key = None   # force a reload even if this id was cached
        self._start_preview_async(work, show, "model")

    @pyqtSlot(result="QVariantList")
    def ownModels(self):
        """This user's own finished projects, eligible to continue training
        from. Same eligibility InferenceVM.projects() uses — a checkpoint, an
        architecture and a tokenizer all on disk — minus the project currently
        being created (fine-tuning a project from itself makes no sense)."""
        rows = []
        try:
            projects = self._project.list_projects() or {}
        except Exception:
            projects = {}
        for name, path in projects.items():
            if path == self._draft.project_path:
                continue
            try:
                state = Project(path).workflow_state()
            except Exception:
                continue
            if has_usable_weights(state):
                rows.append({"name": name, "path": path})
        rows.sort(key=lambda r: r["name"].lower())
        return rows

    @pyqtSlot(result="QVariantList")
    def schedulerOptions(self):
        """LR-scheduler choices for the advanced hyperparameter controls."""
        try:
            return [dict(key=k, name=v.get("name", k),
                         description=v.get("description", ""))
                    for k, v in hyperparameter_manager.get_scheduler_options().items()]
        except Exception:
            return []

    @pyqtSlot(result="QVariantList")
    def quantizationOptions(self):
        """Quantization choices for the fine-tune branch (QLoRA).

        4-bit/8-bit need a CUDA graphics card AND the bitsandbytes library. On a
        machine without either they are hidden rather than offered and quietly
        ignored — the memory estimate beside them would promise a saving the run
        can't deliver. `capabilities.reason` explains the absence in the info
        button next to the dropdown.

        Some architectures also break under a specific saver even on a capable
        card — Mixture-of-Experts models crash in bitsandbytes' 8-bit matmul,
        and rwkv can't be saved under either. Those are withdrawn here rather
        than in the model browser, because the model is picked several steps
        before this one and they train perfectly well at full size.
        """
        try:
            options = hyperparameter_manager.get_quantization_options().items()
        except Exception:
            return []

        caps = self._capabilities or {}
        low_bit_ok = bool(caps.get("cuda") and caps.get("bitsandbytes"))
        blocked = pretrained_manager.unsupported_quantization(self._base_model_type())
        return [dict(key=k, name=v.get("name", k),
                     description=v.get("description", ""))
                for k, v in options
                if (low_bit_ok or k not in ("4bit", "8bit")) and k not in blocked]

    def _base_model_type(self) -> str:
        """The chosen base model's architecture family, or '' if not resolvable.

        Read from the DOWNLOADED snapshot, so it needs no network and reflects
        the weights actually on disk. Never raises: an unknown family just means
        no option is withdrawn, which is the pre-existing behaviour.
        """
        try:
            cfg = Project(self._draft.project_path).read_config().get("model_config", {})
            snapshot = cfg.get("base_snapshot_dir")
            if not snapshot:
                return ""
            from transformers import AutoConfig
            return getattr(AutoConfig.from_pretrained(
                snapshot, local_files_only=True), "model_type", "") or ""
        except Exception:
            return ""

    @pyqtSlot(result="QVariantList")
    def precisionOptions(self):
        """Precision choices (auto/fp32/fp16/bf16) for the from-scratch branch."""
        try:
            return [dict(key=k, name=v.get("name", k),
                         description=v.get("description", ""))
                    for k, v in hyperparameter_manager.get_precision_options().items()]
        except Exception:
            return []

    @pyqtSlot(result="QVariantMap")
    @pyqtSlot(str, result="QVariantMap")
    def defaultHyperparameters(self, model_size="small"):
        ds_size = 0
        try:
            ds_size = int(str(self._config().get("dataset_stats", {})
                              .get("num_samples", 100000)))
        except Exception:
            ds_size = 100000
        hp = hyperparameter_manager.get_default_hyperparameters(model_size, ds_size or 100000)
        if not self._draft.hyperparams:
            self._draft.hyperparams = dict(hp)
        return hp

    # ======================================================================
    # Live preview (one channel shared by every step)
    #
    # The Widgets dialogs each had their own preview pane (dataset samples,
    # before/after cleaning, tokenisation, size estimates). Rather than five
    # bespoke mechanisms, every step publishes into this single `preview` map
    # and PreviewPane.qml renders whichever fields are populated:
    #   kind    - which step produced it (also tells QML what to render)
    #   busy    - a background fetch is in flight
    #   error   - failed to build a preview (never fatal)
    #   lines   - [{label, value}] rows for estimates / stats
    #   before/after - text panes for the preprocessing diff
    #   note    - a plain-language sentence under the preview
    # ======================================================================
    @pyqtProperty("QVariantMap", notify=previewChanged)
    def preview(self):
        return dict(self._preview)

    @pyqtProperty("QVariant", notify=capabilitiesChanged)
    def capabilities(self):
        """Hardware probe result (cuda/bf16/vram/reason). Empty {} until the
        hyperparameters step has triggered the async fetch at least once."""
        return dict(self._capabilities)

    def _set_preview(self, **fields):
        base = {"kind": "", "busy": False, "error": "", "lines": [],
                "before": "", "after": "", "note": ""}
        base.update(fields)
        self._preview = base
        self.previewChanged.emit()

    @pyqtSlot()
    def refreshPreview(self):
        """Rebuild the preview for the CURRENT step. Safe to call on every
        keystroke/spin — the cheap steps recompute inline and the expensive
        ones (which touch the dataset on disk) run off-thread."""
        # While Next is running (downloading, preprocessing, training a
        # tokenizer) the same dataset is already being read. Don't pile a
        # preview load on top of it.
        if self._busy:
            return
        step = wizard_steps.by_id(self.currentStepId)
        builder = step.preview if step else None
        if builder is None:
            # A step with no preview of its own (name, branch, tokenizer)
            # blanks the pane — so its cache key has to go with it. Leave the
            # key behind and the step we came FROM never rebuilds on the way
            # back: its key still "matches", so the builder returns early and
            # the pane stays empty for the rest of the wizard.
            self._preview_key = None
            self._set_preview()
            return
        try:
            builder(self)
        except Exception as e:                    # a preview must never crash a step
            self._set_preview(kind=self.currentStepId, error=f"{type(e).__name__}: {e}")

    def _start_preview_async(self, work_fn, on_result, kind):
        """Run a preview off the UI thread.

        Deliberately NOT _start_async: that one advances the wizard when the
        work succeeds, which is right for Next and wrong for a preview.

        Previews are fired on every click/step change, so several can overlap.
        A stale one must not overwrite a newer one's result — hence the token.
        """
        self._preview_token += 1
        token = self._preview_token
        self._set_preview(kind=kind, busy=True)

        def done(ok, message, result):
            if token != self._preview_token:
                return                      # superseded by a newer request
            if ok:
                try:
                    on_result(result)
                except Exception as e:
                    self._preview_key = None    # don't cache a failure
                    self._set_preview(kind=kind, error=str(e))
            else:
                self._preview_key = None
                self._set_preview(kind=kind, error=message)

        run_job(self, work_fn, done)

    # ---- per-step preview builders ---------------------------------------
    def _preview_dataset(self):
        if self._draft.dataset_source == "local":
            self._preview_dataset_local()
            return
        key = self._draft.dataset_input
        if not key:
            self._preview_key = None
            self._set_preview(kind="dataset",
                              note="Pick a dataset to see a few real examples.")
            return
        # Loading a dataset is expensive. Component.onCompleted, the step-change
        # handler and the row click can all fire for the same selection — only
        # load once per key.
        if self._preview_key == ("dataset", key):
            return
        self._preview_key = ("dataset", key)

        def work():
            # Checked on the worker thread: probing the cache can be slow, and
            # previewing a dataset that isn't downloaded yet would surface a
            # scary error on a step where "not downloaded" is the normal state.
            if not self._datasets.check_dataset_downloaded(key):
                return None
            return self._datasets.preview_dataset(key, num_samples=10)

        def show(samples):
            if samples is None:
                self._set_preview(
                    kind="dataset",
                    note="Not downloaded yet — press Next to fetch it, then "
                         "examples appear here.")
                return
            lines = []
            for i, s in enumerate(samples or [], start=1):
                if isinstance(s, dict) and s.get("error"):
                    self._set_preview(kind="dataset", error=s["error"])
                    return
                text = s.get("text", s) if isinstance(s, dict) else s
                lines.append({"label": f"Example {i}", "value": _clip(str(text), 300)})
            if not lines:
                self._set_preview(kind="dataset",
                                  note="Downloads on Next — examples appear afterwards.")
                return
            self._set_preview(kind="dataset", lines=lines,
                              note="Real rows from this dataset. Your model learns "
                                   "to continue text that looks like this.")

        self._start_preview_async(work, show, "dataset")

    def _preview_dataset_local(self):
        path = self._draft.dataset_input
        if not path:
            self._preview_key = None
            self._set_preview(kind="dataset",
                              note="Drag a file or a folder in, or browse for one.")
            return
        if self._busy:   # the selection parse (pick()) is already reading it
            self._set_preview(kind="dataset", busy=True, note="Reading the files…")
            return
        if self._draft.local_parse_error:
            self._preview_key = None
            self._set_preview(kind="dataset", error=self._draft.local_parse_error)
            return
        key = ("dataset", "local", path, self._draft.dataset_columns
               and tuple(sorted(self._draft.dataset_columns.items())))
        if self._preview_key == key:
            return
        self._preview_key = key
        choice = self._draft.dataset_columns or self._guessed_columns() or None

        def work():
            return self._datasets.preview_dataset(
                num_samples=10, source_path=path, choice=choice)

        def show(samples):
            lines = []
            for i, s in enumerate(samples or [], start=1):
                if isinstance(s, dict) and s.get("error"):
                    self._set_preview(kind="dataset", error=s["error"])
                    return
                text = s.get("text", s) if isinstance(s, dict) else s
                label = s.get("label") if isinstance(s, dict) else None
                lines.append({"label": label or f"Example {i}",
                              "value": _clip(str(text), 300)})
            if not lines:
                self._set_preview(kind="dataset", note="No examples to preview yet.")
                return
            self._set_preview(kind="dataset", lines=lines,
                              note="Real rows from your files. Your model learns "
                                   "to continue text that looks like this.")

        self._start_preview_async(work, show, "dataset")

    def _preview_preprocess(self):
        methods = list(self._draft.preprocess_methods)
        cfg = self._config()
        source = self._draft.dataset_source or cfg.get("dataset_source", "hub")
        if source == "local":
            name = self._draft.dataset_input or cfg.get("dataset_path", "")
            source_path = name
            choice = self._draft.dataset_columns or cfg.get("dataset_columns")
        else:
            name = self._draft.dataset_input or cfg.get("dataset_name", "")
            source_path = None
            choice = None
        if not name:
            self._preview_key = None
            self._set_preview(kind="preprocess", note="No dataset selected yet.")
            return
        # Toggling an option or the regex changes the result, so both are part
        # of the key — but re-entering the step with the same options is a no-op.
        key = ("preprocess", source, name, tuple(sorted(methods)),
              self._draft.preprocess_regex)
        if self._preview_key == key:
            return
        self._preview_key = key
        regex = self._draft.preprocess_regex

        def work():
            # Pull extra rows so we can still reach 10 non-blank ones after
            # skipping section separators.
            samples = self._datasets.preview_dataset(
                name, num_samples=25, source_path=source_path, choice=choice)
            pairs = []
            for s in samples or []:
                text = s.get("text", "") if isinstance(s, dict) else str(s)
                if not (text and text.strip()):     # skip blank separators
                    continue
                after = (dataset_preprocessor.preview_preprocessing(
                         text, methods, regex) or {}).get("after", text)
                pairs.append((text, after))
                if len(pairs) >= 10:
                    break
            return pairs

        def show(pairs):
            if not pairs:
                self._set_preview(kind="preprocess",
                                  note="No sample text available to preview.")
                return
            # Number each example so the left/right rows line up 1:1.
            before = "\n".join(f"{i}. {_clip(raw, 160)}"
                               for i, (raw, _) in enumerate(pairs, 1))
            after = "\n".join(f"{i}. {_clip(aft, 160)}"
                              for i, (_, aft) in enumerate(pairs, 1))
            unchanged = all(r == a for r, a in pairs)
            note = (f"{len(pairs)} examples. No visible change — this text is "
                    "already clean. Apply still processes the whole dataset."
                    if unchanged else
                    f"{len(pairs)} examples. Left: original. Right: what the "
                    "model will actually see.")
            self._set_preview(
                kind="preprocess",
                before=before, after=after,
                note=(note + dataset_choice.filter_note(
                    methods, self._parse_result())).strip())

        self._start_preview_async(work, show, "preprocess")

    def _preview_architecture(self):
        cfg = {"n_layers": self._draft.arch_layers, "d_model": self._draft.arch_dmodel,
               "n_heads": self._draft.arch_heads, "context_window": self._draft.arch_context,
               "vocab_size": self._tokenizer_vocab() or 30000}
        est = estimates.estimate_model_size(cfg)
        params = est.get("num_params", 0)
        # Same estimator the Hyperparameters step uses, so the two tabs agree.
        # Batch size isn't chosen yet here, so assume 16 (stated in the note).
        mem = estimates.estimate_memory(
            cfg, {"batch_size": 16, "optimizer": "adamw", "quantization": "none"})
        vram = mem.get("recommended_gpu_vram_gb", 0)
        lines = [
            {"label": "Parameters",
             "value": f"{est.get('num_params_millions', 0):.1f}M"},
            # Peak GPU memory to TRAIN (weights + gradients + optimizer state +
            # the activations kept each step), NOT the size of a saved file.
            {"label": "GPU memory to train (batch 16)",
             "value": f"~{vram:.1f} GB"},
            {"label": "Saved checkpoint file",
             "value": f"{(params * 12) / 1e9:.2f} GB"},
        ]
        longest = self._longest_example_line()
        if longest:
            lines.append(longest)
        note = ("GPU-memory estimate assumes a batch size of 16 — set the real "
                "batch size on the Hyperparameters step and this grows with it. "
                "It counts the weights, a gradient per weight, the optimizer's "
                "state, and the activations held for each step, which is why it "
                "far exceeds the model's own size.")
        # Chinchilla-style sanity check against the dataset actually chosen.
        try:
            ds = int(str(self._config().get("dataset_stats", {})
                         .get("num_samples", 0)))
            if ds:
                fit = estimates.check_dataset_compatibility(
                    est.get("num_params", 0), ds)
                lines.append({"label": "Fit for your dataset",
                              "value": str(fit.get("status", "")).upper()})
                note = fit.get("message", note)
        except Exception:
            pass
        if self._draft.arch_dmodel % max(self._draft.arch_heads, 1) != 0:
            self._set_preview(kind="architecture", lines=lines,
                              error="Hidden dim must divide evenly by the number "
                                    "of heads.")
            return
        self._set_preview(kind="architecture", lines=lines, note=note)

    def _preview_model(self):
        if self._draft.base_source == "checkpoint":
            own = next((p for p in self.ownModels()
                        if p["path"] == self._draft.base_checkpoint), None)
            if not own:
                self._set_preview(
                    kind="model",
                    note="Pick one of your own trained projects to keep training.")
                return
            cfg = Project(own["path"]).read_config().get("model_config", {})
            self._set_preview(
                kind="model",
                lines=[{"label": "Base project", "value": own["name"]},
                       {"label": "Layers", "value": str(cfg.get("n_layers", "?"))},
                       {"label": "Hidden dim", "value": str(cfg.get("d_model", "?"))},
                       {"label": "Context window",
                        "value": f"{cfg.get('context_window', '?')} tokens"},
                       {"label": "Vocabulary",
                        "value": f"{cfg.get('vocab_size', 0):,}"}],
                note=f"Keeps training '{own['name']}' — starting from the model "
                     "it already learned — on the new material from this "
                     "project's dataset.")
            return
        key = self._draft.base_model
        m = self.PRETRAINED_MODELS.get(key)
        if m:
            self._set_preview(
                kind="model",
                lines=[{"label": "Model", "value": m.get("name", key)},
                       {"label": "Layers", "value": str(m.get("n_layers", "?"))},
                       {"label": "Hidden dim", "value": str(m.get("d_model", "?"))},
                       {"label": "Context window",
                        "value": f"{m.get('context_window', '?')} tokens"},
                       {"label": "Vocabulary", "value": f"{m.get('vocab_size', 0):,}"}],
                note=m.get("description", ""))
            return

        # A Hub search result. Its architecture is a preview or an estimate —
        # never crash the step over it — so every field is a tolerant .get()
        # until selectModel()'s async fetch has actually landed.
        row = self._model_search.model_catalog.get(key)
        if not row:
            self._set_preview(kind="model",
                              note="Pick a base model to see its specification.")
            return
        arch = self._model_arch_cache.get(key)
        if not arch:
            self._set_preview(kind="model", busy=True,
                              note=f"Fetching {row.get('name', key)}'s details…")
            return
        max_ctx = arch.get("max_context")
        vocab = arch.get("vocab_size")
        note = row.get("description", "")
        if isinstance(max_ctx, int) and max_ctx > 1024:
            note += (f" Training will cap its context window at 1024 tokens "
                      f"(it supports {max_ctx}) to keep memory use reasonable.")
        self._set_preview(
            kind="model",
            lines=[{"label": "Model", "value": row.get("name", key)},
                   {"label": "Layers", "value": str(arch.get("n_layers", "?"))},
                   {"label": "Hidden dim", "value": str(arch.get("d_model", "?"))},
                   {"label": "Context window",
                    "value": f"{max_ctx if max_ctx is not None else '?'} tokens"},
                   {"label": "Vocabulary",
                    "value": f"{vocab:,}" if isinstance(vocab, int) else "?"}],
            note=note)

    def _ensure_capabilities_probed(self):
        """Kick off the hardware probe once, off the UI thread. probe() itself
        is lru_cached, so a repeat call is cheap — but the FIRST call touches
        torch.cuda and must never run on the UI thread (1-2s CUDA init)."""
        if self._capabilities_requested:
            return
        self._capabilities_requested = True

        def done(ok, message, result):
            if ok and result:
                self._capabilities = result
                self.capabilitiesChanged.emit()
                # The memory estimate was computed before the probe landed, so
                # it assumed full precision. Redo it now that we know better.
                if self.currentStepId == "hyperparameters":
                    self.refreshPreview()

        run_job(self, capabilities.probe, done)

    def _preview_hyperparameters(self):
        self._ensure_capabilities_probed()
        hp = dict(self._draft.hyperparams or {})
        longest = self._longest_example_line()
        if not hp:
            self._set_preview(kind="hyperparameters", note="Using defaults.",
                              lines=[longest] if longest else [])
            return
        mc = dict(self._config().get("model_config", {}) or {})
        # Price the window the user is looking at right now, not the one saved
        # on the way in — otherwise moving the spinbox leaves the GPU-memory
        # readout stale, which is the number it exists to move.
        if self._draft.mode == "finetune" and mc.get("base_source") == "hf":
            mc["context_window"] = int(self.hpContext or mc.get("context_window", 1024))
        lines = []
        if longest:
            lines.append(longest)
        try:
            # Same estimator as the Architecture step — here with the REAL batch
            # size, so this number tracks the batch-size box and matches the
            # earlier tab when batch == 16.
            mem = estimates.estimate_memory(mc, hp, self._capabilities)
            bs = int(hp.get("batch_size", 16) or 16)
            lines.append({"label": f"GPU memory to train (batch {bs})",
                          "value": f"~{mem.get('recommended_gpu_vram_gb', 0):.1f} GB"})
        except Exception:
            pass
        # No training-time line: the estimator assumed a fixed 100 samples/sec
        # for every machine and model, so the number was wrong by an order of
        # magnitude either way. Deleted in v0.22.6 — the honest answer comes
        # from the Dashboard once the run is measuring itself.
        self._set_preview(
            kind="hyperparameters", lines=lines,
            note="Rough estimates on typical GPU throughput — treat them as a "
                 "ballpark, not a promise.")

    # ======================================================================
    # Navigation
    # ======================================================================
    @pyqtSlot()
    def next(self):
        """Check the step's ONE rule, then save it to disk (auto-save) and advance.

        The rule is the same one canAdvance asks — here for the message rather
        than the bool, so the two can't drift apart again. Heavy steps run
        off-thread; advancing happens in _async_done on success.
        """
        if self._busy:
            return
        step = wizard_steps.by_id(self.currentStepId)
        if step is None or step.apply is None:
            return
        msg = step.validate(self._draft, self._rule_state())
        if msg:
            self._set_error(msg)
            return
        self._set_error("")
        step.apply(self)

    @pyqtSlot()
    def back(self):
        if self._busy:
            return
        if self._step > 0:
            self._step -= 1
            self._set_error("")
            self.stepChanged.emit()
            self.stateChanged.emit()

    @pyqtSlot(int)
    def goToStep(self, index):
        """Back-only free movement: jump to any completed (<= current) step.

        Forward is gated — advancing to the next step must go through next()."""
        if self._busy:
            return
        if 0 <= index <= self._step:
            self._step = index
            self._set_error("")
            self.stepChanged.emit()
            self.stateChanged.emit()

    def _advance(self):
        ids = self._step_ids()
        if self._step < len(ids) - 1:
            self._step += 1
            self.stepChanged.emit()
            self.stateChanged.emit()
        else:
            self.finished.emit(self._draft.project_path)

    # ======================================================================
    # Per-step Next handlers
    # ======================================================================
    def _next_name(self):
        if self._draft.project_path:          # revisiting an already-created project
            self._advance()
            return
        name = self._draft.name_input.strip()
        try:
            path = self._project.create_project(name)
        except Exception as e:
            self._set_error(str(e))
            return
        self._draft.project_path = path
        self._draft.project_name = name
        self._draft.invalidate()      # the project it describes now exists
        self.projectChanged.emit()
        self._advance()

    def _next_branch(self):
        m = self._draft.mode_input
        self._write_config({"build_mode": m})
        self._draft.mode = m
        self.modeChanged.emit()
        self.stepsChanged.emit()     # step list reshapes for the chosen branch
        self._advance()

    @staticmethod
    def _split_row_count(ds):
        """Row count of the split training actually trains on, so
        defaultHyperparameters() and the architecture preview see the real
        dataset size instead of the 100000 fallback. Must match the split
        choice in backend/templates/defs_tail.py exactly, or the preview lies
        about what training will do. Decoration on top of a successful
        load — any failure here is swallowed, never lets the step fail."""
        try:
            d = ds
            if hasattr(d, "keys"):
                split = "train" if "train" in d else next(iter(d.keys()))
                d = d[split]
            return len(d)
        except Exception:
            return None

    def _next_dataset(self):
        # Anti-drift rule (spec §3.1): every selection writes ALL THREE
        # identity fields together, keyed off dataset_source — never off
        # dataset_path being truthy — so a Hub pick can zero a prior local
        # path back out instead of silently training on it under a new name.
        if self._draft.dataset_source == "local":
            self._next_dataset_local()
        else:
            self._next_dataset_hub()

    def _next_dataset_hub(self):
        key = self._draft.dataset_input or self._config().get("dataset_name")
        # An explicit override from the column picker (spec §4.2 — shown for
        # Hub too); None means "use the guess", exactly as the local path.
        choice = self._draft.dataset_columns

        def work():
            # Real backend call (network) — mirrors the old DatasetDialog.
            ds = self._datasets.download_dataset(
                key, project_path=self._draft.project_path,
                progress_callback=self._emit_status,
                choice=choice,
            )
            return key, self._split_row_count(ds)

        def on_success(res):
            name, n = res
            updates = {"dataset_source": "hub", "dataset_path": "",
                       "dataset_name": name, "status": "dataset_selected"}
            if choice is not None:
                updates["dataset_columns"] = choice
            self._add_dataset_stats(updates, n)
            self._write_config(updates)

        self._start_async(work, on_success)

    def _next_dataset_local(self):
        path = self._draft.dataset_input
        result = self._draft.local_parse["result"]
        choice = self._draft.dataset_columns
        if result.columns is not None and not result.mixed_headers and choice is None:
            choice = self._guessed_columns()
        name = Path(path).name

        def work():
            # source_path short-circuits DatasetManager straight to
            # local_dataset.py (spec §3.2) — a fresh parse (§3.3: no cache),
            # this time through ensure_text_column so the row count matches
            # what actually gets saved.
            ds = self._datasets.download_dataset(
                name, project_path=self._draft.project_path,
                progress_callback=self._emit_status,
                source_path=path, choice=choice,
            )
            return self._split_row_count(ds)

        def on_success(n):
            updates = {"dataset_source": "local", "dataset_path": path,
                       "dataset_name": name, "status": "dataset_selected"}
            if choice is not None:
                updates["dataset_columns"] = choice
            self._add_dataset_stats(updates, n)
            self._write_config(updates)

        self._start_async(work, on_success)

    def _next_preprocess(self):
        # Which dataset this project trains on is one question with one owner
        # (prepared_dataset.Source) — the VM asks it instead of re-deriving
        # "local means dataset_path, hub means dataset_name" here.
        source = prepared_dataset.Source.from_config(self._config())
        methods = list(self._draft.preprocess_methods)
        regex = self._draft.preprocess_regex

        def work():
            ok, msg = self._datasets.preprocess_and_save(
                source.name, methods, self._draft.project_path, self._emit_status,
                regex=regex, source_path=source.path or None,
                choice=source.columns,
            )
            if not ok:
                raise RuntimeError(msg)
            return True

        def on_success(_res):
            self._write_config({"status": "dataset_preprocessed"})

        self._start_async(work, on_success)

    def _next_tokenizer(self):
        # Pre-trained: download a ready-made tokenizer (no training).
        if self._draft.tokenizer_mode == "pretrained":
            name = self._draft.base_tokenizer

            def work_pre():
                tokenizer_manager.load_pretrained_tokenizer(
                    name, self._draft.project_path, self._emit_status,
                )
                info = tokenizer_manager.get_tokenizer_info(self._draft.project_path)
                return info, self._measure_token_lengths()

            def on_pre(result):
                info, lengths = result
                if info:
                    self._write_config({"tokenizer": info,
                                        "status": "tokenizer_ready",
                                        **self._stats_update(lengths)})

            self._start_async(work_pre, on_pre)
            return

        # Custom: train a tokenizer on the preprocessed dataset.
        ttype = self._draft.tokenizer_type or "bpe"
        vocab = int(self._draft.vocab_size or 30000)

        def work():
            tokenizer_manager.train_tokenizer(
                ttype, self._draft.project_path, vocab, None, self._emit_status,
            )
            info = tokenizer_manager.get_tokenizer_info(self._draft.project_path)
            return info, self._measure_token_lengths()

        def on_success(result):
            info, lengths = result
            if info:
                self._write_config({"tokenizer": info, "status": "tokenizer_ready",
                                    **self._stats_update(lengths)})

        self._start_async(work, on_success)

    def _next_architecture(self):
        cfg = self._draft.architecture_config(self._tokenizer_vocab())
        self._write_config({"model_config": cfg, "model_type": "custom"})
        try:
            architecture_builder.generate_model_file(cfg, self._draft.project_path)
        except Exception as e:
            # Non-fatal: config is saved; defs.py can be regenerated later.
            self._emit_status(f"Warning: could not generate defs.py — {e}")
        self._advance()

    # LoRA defaults for either fine-tune source — small adapters on top of the
    # frozen base, so the user never has to know what r/alpha/dropout mean.
    _LORA_DEFAULTS = {"enabled": True, "r": 8, "alpha": 16, "dropout": 0.05}

    def _next_model(self):
        if self._draft.base_source == "checkpoint":
            self._next_model_checkpoint()
        else:
            self._next_model_hf()

    def _next_model_hf(self):
        key = self._draft.base_model
        entry = self.PRETRAINED_MODELS.get(key)
        if entry:
            self._next_model_hf_pinned(key, entry)
            return
        self._next_model_hf_hub(key, self._model_search.model_catalog.get(key))

    def _next_model_hf_pinned(self, key, entry):
        # This is a BLACKLIST filter: it only works because PRETRAINED_MODELS
        # is a small, fixed catalog we control. Adding a new key to an entry
        # (e.g. downloads/likes/supported) must also be excluded here, or it
        # silently lands in config.json's model_config. `max_context` is
        # deliberately NOT excluded — model_config is exactly where it belongs.
        model_cfg = {k: v for k, v in entry.items()
                     if k not in ("tokenizer_model", "hf_model_id", "description")}
        tok_model = entry.get("tokenizer_model", "gpt2")
        hf_id = entry.get("hf_model_id", "gpt2")

        def work():
            from backend.pretrained_manager import download_pretrained_model
            snapshot_dir = download_pretrained_model(
                hf_id, progress_callback=self._emit_status,
            )
            # Fetch the matching pretrained tokenizer (network) so the
            # fine-tune project is trainable without a separate tokenizer step.
            tokenizer_manager.load_pretrained_tokenizer(
                tok_model, self._draft.project_path, self._emit_status,
            )
            return (snapshot_dir,
                    tokenizer_manager.get_tokenizer_info(self._draft.project_path),
                    self._measure_token_lengths())

        def on_success(result):
            snapshot_dir, info, lengths = result
            cfg = dict(model_cfg)
            cfg["base_source"] = "hf"
            cfg["base_model_name"] = hf_id
            cfg["base_snapshot_dir"] = snapshot_dir
            cfg["lora"] = dict(self._LORA_DEFAULTS)
            updates = {"model_config": cfg, "model_type": cfg.get("type", "gpt2"),
                       **self._stats_update(lengths)}
            if info:
                updates["tokenizer"] = info
            self._write_config(updates)
            self._generate_model_file(cfg)

        self._start_async(work, on_success)

    def _next_model_hf_hub(self, repo_id, row):
        """An arbitrary model picked from a live Hub search. Unlike the pinned
        catalog, its architecture isn't known up front — it only comes out
        once the weights are downloaded, via resolve_architecture()."""

        def work():
            from backend.pretrained_manager import (
                download_pretrained_model, resolve_architecture,
            )
            snapshot_dir = download_pretrained_model(
                repo_id, progress_callback=self._emit_status,
            )
            arch = resolve_architecture(snapshot_dir)
            # The tokenizer is THIS model's own — never the hardcoded "gpt2"
            # the pinned catalog uses.
            tokenizer_manager.load_pretrained_tokenizer(
                repo_id, self._draft.project_path, self._emit_status,
            )
            return (snapshot_dir, arch,
                    tokenizer_manager.get_tokenizer_info(self._draft.project_path),
                    self._measure_token_lengths())

        def on_success(result):
            snapshot_dir, arch, info, lengths = result
            max_context = int(arch.get("max_context") or 1024)
            cfg = {
                "type": "hf",
                "vocab_size": int(arch["vocab_size"]),
                "n_layers": int(arch["n_layers"]),
                "d_model": int(arch["d_model"]),
                "n_heads": int(arch["n_heads"]),
                # STARTING value, not the final word: context_window becomes
                # CTX_LEN in the generated defs.py, which pads every training
                # example out to it, so a model's real max (e.g. 32768) would
                # blow up memory on the first batch. The Hyperparameters step
                # can raise it from here, up to max_context.
                "context_window": min(max_context, 1024),
                # The model's OWN ceiling. Above it there is no position for
                # the model to look up — a crash, not a slow run — so this is
                # what bounds the Hyperparameters spinbox.
                "max_context": max_context,
                "base_source": "hf",
                "base_model_name": repo_id,
                "base_snapshot_dir": snapshot_dir,
                "lora": dict(self._LORA_DEFAULTS),
            }
            updates = {"model_config": cfg, "model_type": "hf",
                       **self._stats_update(lengths)}
            if info:
                updates["tokenizer"] = info
            self._write_config(updates)
            self._generate_model_file(cfg)

        self._start_async(work, on_success)

    def _next_model_checkpoint(self):
        base_path = self._draft.base_checkpoint
        ckpt_file = self._pick_checkpoint_file(base_path)
        if not ckpt_file:
            self._set_error("That project has no saved checkpoint to continue from.")
            return
        base_cfg = Project(base_path).read_config()
        base_model_cfg = base_cfg.get("model_config")
        if not base_model_cfg:
            self._set_error("That project has no saved architecture to match.")
            return

        def work():
            # Same tokenizer as the base project — the checkpoint's vocabulary
            # IS that tokenizer, so this project must use the identical one.
            tok_dst = Path(self._draft.project_path) / "tokenizer"
            if tok_dst.exists():
                shutil.rmtree(tok_dst)
            shutil.copytree(Path(base_path) / "tokenizer", tok_dst)
            return True

        def on_success(_res):
            # Copied verbatim, never re-derived: every dimension here must
            # match the checkpoint exactly or loading it will fail.
            cfg = dict(base_model_cfg)
            cfg["base_source"] = "checkpoint"
            cfg["base_checkpoint"] = ckpt_file
            cfg["lora"] = dict(self._LORA_DEFAULTS)
            updates = {"model_config": cfg, "model_type": cfg.get("type", "gpt2")}
            if base_cfg.get("tokenizer"):
                updates["tokenizer"] = base_cfg["tokenizer"]
            self._write_config(updates)
            self._generate_model_file(cfg)

        self._start_async(work, on_success)

    def _pick_checkpoint_file(self, project_path):
        """Prefer best.pth (lowest validation loss); else the highest-numbered
        epoch checkpoint (files are named '<epoch>.pth')."""
        ckpt = Project(project_path).preferred_checkpoint()
        return str(ckpt) if ckpt else None

    def _generate_model_file(self, model_cfg):
        try:
            architecture_builder.generate_model_file(model_cfg, self._draft.project_path)
        except Exception as e:
            # Non-fatal: config is saved; defs.py can be regenerated later.
            self._emit_status(f"Warning: could not generate defs.py — {e}")

    def _next_hyperparameters(self):
        hp = wizard_rules.effective_hyperparams(self._draft)
        model_cfg = dict(self._config().get("model_config", {}) or {})
        updates = {}
        # Fine-tuning a ready-made model is the one case where this step owns
        # the context window (scratch settled it back on the Architecture step,
        # and a `checkpoint` base is locked to the size it was trained at — its
        # weights load with strict=True, so a different window is a crash).
        if self._draft.mode == "finetune" and model_cfg.get("base_source") == "hf":
            ceiling = int(model_cfg.get("max_context")
                          or model_cfg.get("context_window") or 1024)
            new_ctx = min(int(self.hpContext or ceiling), ceiling)
            if new_ctx != model_cfg.get("context_window"):
                model_cfg["context_window"] = new_ctx
                updates["model_config"] = model_cfg
                self._generate_model_file(model_cfg)
        self._draft.hyperparams = hp
        updates.update({"hyperparameters": hp, "status": "ready"})
        self._write_config(updates)
        self._advance()   # last step -> finished(projectPath)

    # ======================================================================
    # Async plumbing (thread lifetime itself lives in ui/bridge/jobs.py)
    # ======================================================================
    def _start_async(self, work_fn, on_success):
        self._on_success = on_success
        self._busy = True
        self.busyChanged.emit()
        self.stateChanged.emit()
        self._worker = run_job(self, work_fn, self._async_done)

    def _async_done(self, ok, message, result):
        self._busy = False
        cb, self._on_success = self._on_success, None
        if ok:
            try:
                if cb:
                    cb(result)
            except Exception as e:
                self.busyChanged.emit()
                self.stateChanged.emit()
                self._set_error(str(e))
                return
            self.busyChanged.emit()
            self._advance()
        else:
            self.busyChanged.emit()
            self.stateChanged.emit()
            self._set_error(message)
        # NB: do NOT drop the thread reference here — this runs from inside the
        # worker's run(). jobs.run_job releases it on `finished` instead.

    # ======================================================================
    # Config helpers
    # ======================================================================
    def _config(self):
        return self._draft.config()

    def _write_config(self, updates):
        """The ONE config writer — and so the one place the draft's cached
        workflow state is dropped (see project_draft.ProjectDraft)."""
        if not self._draft.project_path:
            return
        Project(self._draft.project_path).update_config(updates)
        self._draft.invalidate()

    def _tokenizer_vocab(self):
        return Project(self._draft.project_path).vocab_size() \
            if self._draft.project_path else None

    # ======================================================================
    # Small setters used by workers / internals
    # ======================================================================
    def _emit_status(self, msg):
        self._status = str(msg)
        self.statusChanged.emit()

    def _set_error(self, msg):
        # A cancel the user asked for is not a failure. Matched as text because
        # the backend wraps download exceptions in its own RuntimeError, which
        # keeps the original type name in the message.
        if msg and "DownloadCancelled" in msg:
            self._emit_status("Download cancelled.")
            msg = ""
        if msg != self._error:
            self._error = msg or ""
            self.errorChanged.emit()


# ---------------------------------------------------------------------------
# Bind each step's Next handler and preview builder into the wizard_steps table.
#
# This replaces the two `getattr(self, f"_next_{sid}")` / `f"_preview_{sid}"`
# string lookups: a step whose handler is missing now fails HERE, at import,
# instead of silently doing nothing when the user presses Next. The binding
# lives on this side because these touch signals and worker threads, and
# wizard_steps.py must stay Qt-free (it is imported by non-Qt tests).
#
# "configure" is the placeholder dot shown before a branch is picked — never
# navigable, so it has no handler at all.
# ---------------------------------------------------------------------------
wizard_steps.bind_handlers({
    "name": (NewProjectVM._next_name, None),
    "branch": (NewProjectVM._next_branch, None),
    "configure": (None, None),
    "dataset": (NewProjectVM._next_dataset, NewProjectVM._preview_dataset),
    "preprocess": (NewProjectVM._next_preprocess, NewProjectVM._preview_preprocess),
    "tokenizer": (NewProjectVM._next_tokenizer, None),
    "architecture": (NewProjectVM._next_architecture,
                     NewProjectVM._preview_architecture),
    "model": (NewProjectVM._next_model, NewProjectVM._preview_model),
    "hyperparameters": (NewProjectVM._next_hyperparameters,
                        NewProjectVM._preview_hyperparameters),
})
