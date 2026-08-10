"""download_bus.py — one object that knows "something is downloading, this far".

Every download in the app (datasets, pre-trained tokenizers, GPT-2 weights) goes
through huggingface_hub, which reports bytes via a tqdm bar whose unit is 'B'.
Patching `tqdm.update` ONCE at startup catches all of them, so no callback has to
be threaded through three ViewModels and every future download is covered for
free. QML binds the bottom progress strip to this object.
"""

from time import monotonic

from PyQt6.QtCore import QObject, QTimer, pyqtProperty, pyqtSignal, pyqtSlot

from backend.dataset_choice import human_bytes


class DownloadCancelled(Exception):
    """Raised inside the worker thread to abort an in-flight download.

    There is no cancel API in huggingface_hub, but every download reports bytes
    through the tqdm hook below — which runs on the downloading thread, once per
    chunk. Raising from there IS the cancel. Partly-written files stay on disk;
    huggingface resumes from them if the user starts the same download again.
    """


class _Sink:
    """Swallows a progress bar's console output. The UI strip is the bar now."""

    def write(self, *_a):
        pass

    def flush(self):
        pass

    def isatty(self):
        return False


_SINK = _Sink()

# Config/tokenizer JSONs come down as their own byte bars and finish instantly,
# which made the strip flash to 100% before the real file even started. Anything
# under a megabyte is not worth a progress bar.
_MIN_TRACKED_BYTES = 1024 ** 2


# Shared with the dataset step's summary line, which is where the KB branch
# comes from — downloads never hit it, _MIN_TRACKED_BYTES keeps the strip
# above a megabyte.
_mb = human_bytes


def _secs(s):
    s = int(s)
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


class DownloadBus(QObject):
    """Aggregate byte progress of every live download. Read-only from QML."""

    # The app builds exactly one of these (main.py, as the "downloads" context
    # property). Anything constructed off that path — a worker job, a headless
    # test — that wants the SAME strip QML is bound to reaches it here, rather
    # than main.py having to thread a reference through every ViewModel.
    _shared = None

    changed = pyqtSignal()
    # Emitted from worker threads; Qt delivers it queued on the UI thread.
    # qlonglong, NOT int: pyqtSignal(int) is a 32-BIT C++ int, so a 3GB total
    # arrived as -1073741824, `active` (total > 0) stayed False and the strip
    # never appeared — for big models only. Byte counts are always 64-bit here.
    _sample = pyqtSignal('qlonglong', 'qlonglong', 'qlonglong')  # bar id, done, total

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bars = {}
        self._done = 0
        self._total = 0
        self._t0 = 0.0
        self._last_emit = 0.0
        self._cancel = False
        self._verb = "Downloading"
        self._sample.connect(self._on_sample)
        # Hides the strip: shortly after a download completes, or after a long
        # silence (a failed/aborted download never reports "done").
        self._hide = QTimer(self)
        self._hide.setSingleShot(True)
        self._hide.timeout.connect(self._reset)
        DownloadBus._shared = self

    @classmethod
    def shared(cls):
        """The one live DownloadBus, lazily created for a caller built before
        main.py's own instance exists. main.py constructs its instance before
        the wizard is reachable, so in the running app this always resolves to
        that one; the lazy fallback only matters for headless tests."""
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    # ------------------------------------------------------------------ QML
    @pyqtProperty(bool, notify=changed)
    def active(self):
        return self._total > 0

    @pyqtProperty(float, notify=changed)
    def progress(self):
        return min(1.0, self._done / self._total) if self._total else 0.0

    @pyqtProperty(str, notify=changed)
    def label(self):
        if not self._total:
            return ""
        text = f"{self._verb} {int(self.progress * 100)}% — {_mb(self._done)} of {_mb(self._total)}"
        eta = self._eta()
        return f"{text} · {eta} left" if eta else text

    @pyqtProperty(str, notify=changed)
    def cancelLabel(self):
        """What the Cancel button calls the thing it stops. It read "Cancel
        download" while the strip beside it said "Reading" — the same job
        named two different ways, which reads as two jobs."""
        return "Cancel read" if self._verb == "Reading" else "Cancel download"

    @property
    def cancelled(self):
        """Plain (non-Qt) read for a worker thread's progress callback — the
        local-dataset job checks this each file to know whether to raise."""
        return self._cancel

    def set_verb(self, verb: str):
        """What the strip calls the thing in progress — 'Downloading' (Hub
        datasets, models) or 'Reading' (the local-dataset parse). Reset to the
        default on _reset() so the next Hub download doesn't say 'Reading'."""
        self._verb = verb or "Downloading"
        self.changed.emit()

    def report(self, key, done, total):
        """Thread-safe progress report for a source that isn't tqdm (the
        local-dataset parse). Same aggregation path as the tqdm hook below,
        signal-marshalled onto the UI thread same as _sample always was."""
        self._sample.emit(key, done, total)

    @pyqtSlot(result=bool)
    def cancel(self):
        """Abort whatever is downloading. Hides the strip straight away.

        Returns whether there was anything to cancel, so a caller (app shutdown)
        knows whether to wait for a worker to unwind. The flag is cleared by the
        reset below rather than here: the worker thread only sees it on its next
        chunk, so it has to survive that long.
        """
        if not self._total:
            return False
        self._cancel = True
        self._bars.clear()
        self._done = self._total = 0
        # ponytail: 1.5s is far longer than the gap between chunks, so the raise
        # always lands first. A handshake back from the worker if that changes.
        self._hide.start(1500)
        self.changed.emit()
        return True

    # -------------------------------------------------------------- internals
    def _eta(self):
        elapsed = monotonic() - self._t0
        if elapsed < 1.5 or self._done <= 0 or self._done >= self._total:
            return ""
        return _secs((self._total - self._done) / (self._done / elapsed))

    def _on_sample(self, key, done, total):
        if not self._bars:
            self._t0 = monotonic()
        self._bars[key] = (done, total)
        self._done = sum(d for d, _ in self._bars.values())
        self._total = sum(t for _, t in self._bars.values())
        self._hide.start(900 if self._done >= self._total else 5000)
        self.changed.emit()

    def _reset(self):
        self._bars.clear()
        self._done = self._total = 0
        self._cancel = False
        self._verb = "Downloading"
        self.changed.emit()

    def install(self):
        """Patch tqdm globally so every byte download reports here. Never raises."""
        try:
            from tqdm import std as _tqdm_std
        except Exception:
            return self

        # huggingface reads its download chunk size per call, and the default
        # 10MB is also the resolution of every byte report — the strip jumped in
        # 10MB steps and a cancel took a whole chunk to land. 1MB is smooth.
        try:
            from huggingface_hub import constants as _hf_constants
            _hf_constants.DOWNLOAD_CHUNK_SIZE = 1024 ** 2
        except Exception:
            pass

        base = _tqdm_std.tqdm
        orig_init = base.__init__
        orig_update = base.update
        bus = self

        def patched_init(self, *args, **kwargs):
            # A tqdm bar with no terminal to draw on disables itself, and a
            # DISABLED bar never advances `n` — which is why byte progress read
            # zero everywhere in a GUI app. Force the byte bars on and point
            # their output at a sink: they exist to be read, not printed.
            if kwargs.get("unit") == "B":
                kwargs["disable"] = False
                kwargs["file"] = _SINK
            orig_init(self, *args, **kwargs)

        base.__init__ = patched_init

        def patched_update(self, n=1):
            result = orig_update(self, n)
            cancelled = False
            try:
                total = getattr(self, "total", None)
                if total and getattr(self, "unit", "") == "B":
                    if bus._cancel:
                        cancelled = True
                    elif total >= _MIN_TRACKED_BYTES:
                        # ponytail: one global 10 Hz throttle, not per-bar. With
                        # several concurrent files a bar can miss a tick; its
                        # next one corrects the total. Per-bar timers if it shows.
                        now = monotonic()
                        if now - bus._last_emit >= 0.1 or self.n >= total:
                            bus._last_emit = now
                            bus._sample.emit(id(self), int(self.n), int(total))
            except Exception:
                pass
            # Outside the except: this one must escape, it IS the cancel.
            if cancelled:
                raise DownloadCancelled("Download cancelled.")
            return result

        base.update = patched_update
        return self
