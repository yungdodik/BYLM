"""InferenceVM — ViewModel for the Inference page (MVVM).

Lets the user pick one of their OWN trained projects, pick which saved
checkpoint to use, type a prompt, and watch the model write a continuation.
`sourceInput` ("project" or "pretrained") selects the mode; the "pretrained"
path (`generateFromHub`) instead loads a ready-made HuggingFace model by repo
id, via `backend.model_loader.load_pretrained_for_inference` — same worker
thread, same LoadedModel shape, no checkpoint.

Everything heavy happens on a QThread, following the same discipline as
TrainingVM: the thread is held (see ui/bridge/jobs.keep_alive) until Qt says
it has finished (a QThread must outlive its own run()), and the model is
dropped off the GPU on every exit path, including stop and crash.

Loading the model goes through ``backend.model_loader.load_for_inference``,
which regenerates and execs the project's ``defs.py`` (with
``build_data=False``, so the training dataset is NOT rebuilt for inference),
loads the checkpoint through the same LoRA-aware path training uses to
resume, and hands back a ``LoadedModel`` this thread releases on every exit
path.

Registered as the QML context property "inferenceVM".
"""

import threading

from PyQt6.QtCore import QObject, QThread, pyqtSlot, pyqtProperty, pyqtSignal

from backend.project_manager import ProjectManager
from backend.project import Project, has_usable_weights
from ui.bridge.jobs import keep_alive


class _GenerateThread(QThread):
    """Load model + checkpoint, then stream a continuation of `prompt`.

    Stays a QThread subclass rather than going through jobs.run_job: this is
    a streaming job (token-by-token, plus a status line) with real domain
    logic (load -> generate -> release), not a fire-and-forget call. Only its
    lifetime bookkeeping (hold until `finished`) is shared, via keep_alive.
    """

    token = pyqtSignal(str)          # a newly generated piece of text
    status = pyqtSignal(str)         # user-facing progress line
    done = pyqtSignal(bool, str)     # success, message

    def __init__(self, project_path, checkpoint_path, prompt,
                 max_new_tokens, temperature, top_k, use_cache=True,
                 source="project", repo_id=None):
        super().__init__()
        self.project_path = project_path
        self.checkpoint_path = checkpoint_path
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.use_cache = use_cache
        self.source = source  # "project" or "pretrained"
        self.repo_id = repo_id
        self.stop_event = threading.Event()
        self.loaded = None

    def request_stop(self):
        self.stop_event.set()

    @staticmethod
    def _device_setting():
        try:
            from config import load_settings
            return load_settings().get('device', 'auto')
        except Exception:
            return 'auto'

    def _conditioning(self):
        """What the model is actually fed — the typed prompt, wrapped in the
        instruction template when the project was TRAINED on one.

        A model trained on instruction data only ever saw questions inside
        '### Instruction: … ### Response:', so a bare question is a shape it
        never learned and it answers with another question. The wrapping stays
        invisible: the page shows the typed prompt plus the generated answer.

        Anything unexpected here (a project whose config.json has gone missing,
        a ready-made Hub model with no project at all) falls back to the raw
        prompt — a slightly worse answer, never a failed generation.
        """
        if self.source == "pretrained" or not self.project_path:
            return self.prompt
        try:
            from backend.dataset_preprocessor import format_instruct
            from backend.project import Project
            if Project(self.project_path).read_config().get('instruct_format'):
                return format_instruct(self.prompt)
        except Exception:
            pass
        return self.prompt

    def run(self):
        import sys

        try:
            if self.source == "pretrained":
                self.status.emit(
                    "Preparing the ready-made model… if it hasn't been "
                    "downloaded before, this can pull several gigabytes and "
                    "take a while."
                )
                from backend.model_loader import load_pretrained_for_inference
                self.loaded = load_pretrained_for_inference(
                    self.repo_id,
                    device_setting=self._device_setting(),
                    progress_callback=self.status.emit,
                )
            else:
                self.status.emit("Loading the model…")
                from backend.model_loader import load_for_inference
                self.loaded = load_for_inference(
                    self.project_path, self.checkpoint_path,
                    device_setting=self._device_setting(),
                )

            if self.stop_event.is_set():
                self.done.emit(True, "Stopped.")
                return

            self.status.emit("Generating…")
            from backend.text_generator import generate
            generate(
                self.loaded.model, self.loaded.tokenizer, self._conditioning(),
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                use_cache=self.use_cache,
                ctx_len=int(self.loaded.model_config.get('context_window', 512)),
                device=self.loaded.device,
                stop_event=self.stop_event,
                on_token=self.token.emit,
            )
            self.done.emit(True, "Stopped." if self.stop_event.is_set() else "Done.")

        except Exception as e:
            self.done.emit(False, str(e))

        finally:
            # However it ended, the model has no reason to stay in VRAM.
            if self.loaded is not None:
                try:
                    self.loaded.release()
                except Exception:
                    pass
            self.loaded = None
            sys.modules.pop('bylm_infer_defs', None)


class InferenceVM(QObject):
    busyChanged = pyqtSignal()
    outputChanged = pyqtSignal()
    statusChanged = pyqtSignal()
    sourceInputChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._project = ProjectManager()
        self._thread = None
        self._busy = False
        self._output = ""
        self._status = ""
        self._source_input = "project"

    # ======================================================================
    # Properties
    # ======================================================================
    @pyqtProperty(bool, notify=busyChanged)
    def busy(self):
        return self._busy

    @pyqtProperty(str, notify=sourceInputChanged)
    def sourceInput(self):
        return self._source_input

    @sourceInput.setter
    def sourceInput(self, value):
        if value != self._source_input:
            self._source_input = value
            self.sourceInputChanged.emit()

    @pyqtProperty(str, notify=outputChanged)
    def output(self):
        return self._output

    @pyqtProperty(str, notify=statusChanged)
    def status(self):
        return self._status

    def _set_status(self, msg):
        if msg != self._status:
            self._status = msg
            self.statusChanged.emit()

    # ======================================================================
    # Pickers
    # ======================================================================
    @pyqtSlot(result="QVariantList")
    def projects(self):
        """The user's projects that can actually run — those with a saved
        checkpoint, an architecture and a tokenizer. A project without weights
        has nothing to generate from, so listing it would only mislead."""
        rows = []
        try:
            projects = self._project.list_projects() or {}
        except Exception:
            projects = {}
        for name, path in projects.items():
            try:
                state = Project(path).workflow_state()
            except Exception:
                continue
            if has_usable_weights(state):
                rows.append({"name": name, "path": path})
        rows.sort(key=lambda r: r["name"].lower())
        return rows

    @pyqtSlot(str, result="QVariantList")
    def checkpoints(self, project_path):
        """Saved checkpoints for a project (path/filename/epoch/step/loss)."""
        if not project_path:
            return []
        try:
            from backend import model_exporter
            return model_exporter.get_checkpoints(project_path)
        except Exception:
            return []

    # ======================================================================
    # Run / stop
    # ======================================================================
    @pyqtSlot(str, str, str, int, float, int, bool)
    def generate(self, project_path, checkpoint_path, prompt,
                 max_new_tokens, temperature, top_k, use_cache=True):
        if self._thread is not None and self._thread.isRunning():
            return
        if not project_path or not checkpoint_path:
            self._set_status("Pick a project and a checkpoint first.")
            return

        self._output = ""
        self.outputChanged.emit()
        self._busy = True
        self.busyChanged.emit()
        self._set_status("Loading the model…")

        self._thread = _GenerateThread(
            project_path, checkpoint_path, prompt,
            max_new_tokens, temperature, top_k, use_cache,
        )
        self._thread.token.connect(self._on_token)
        self._thread.status.connect(self._set_status)
        self._thread.done.connect(self._on_done)
        keep_alive(self, self._thread)
        self._thread.start()

    @pyqtSlot(str, str, int, float, int, bool)
    def generateFromHub(self, repo_id, prompt, max_new_tokens, temperature,
                         top_k, use_cache=True):
        """Same as `generate`, but loads a ready-made HuggingFace model by
        repo id instead of a trained project + checkpoint."""
        if self._thread is not None and self._thread.isRunning():
            return
        if not repo_id:
            self._set_status("Pick a model to use first.")
            return

        self._output = ""
        self.outputChanged.emit()
        self._busy = True
        self.busyChanged.emit()
        self._set_status(
            "Preparing the ready-made model… if it hasn't been downloaded "
            "before, this can pull several gigabytes and take a while."
        )

        self._thread = _GenerateThread(
            None, None, prompt,
            max_new_tokens, temperature, top_k, use_cache,
            source="pretrained", repo_id=repo_id,
        )
        self._thread.token.connect(self._on_token)
        self._thread.status.connect(self._set_status)
        self._thread.done.connect(self._on_done)
        keep_alive(self, self._thread)
        self._thread.start()

    @pyqtSlot()
    def stop(self):
        if self._thread is not None and self._thread.isRunning():
            self._thread.request_stop()
            self._set_status("Stopping…")

    @pyqtSlot()
    def clear(self):
        self._output = ""
        self.outputChanged.emit()
        self._set_status("")

    # ======================================================================
    # Thread plumbing (queued from the worker)
    # ======================================================================
    @pyqtSlot(str)
    def _on_token(self, text):
        self._output += text
        self.outputChanged.emit()

    @pyqtSlot(bool, str)
    def _on_done(self, ok, message):
        self._busy = False
        self.busyChanged.emit()
        self._set_status(message if ok else f"Error: {message}")
        # NB: the thread reference is released on `finished` (see jobs.keep_alive),
        # never here — this handler runs from inside the worker's run().
