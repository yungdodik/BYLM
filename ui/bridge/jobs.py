"""jobs.py — the ONE home for "run this off the UI thread" plumbing.

Three ViewModels (NewProjectVM, TrainingVM, InferenceVM) each hand-rolled a
QThread subclass plus a "hold every live thread in a set, release on
`finished`" pattern, with the same warning comment pasted three times. This
module is that pattern, written once.

The rule it protects (see BYLM/CLAUDE.md): a QThread must outlive its own
`run()`. Two ways to violate that: storing the thread in a single attribute
(a second request overwrites — and frees — the first one mid-run), and
clearing that attribute from a handler that fires from INSIDE run() (the
`done`/`progress` signals do; `finished` does not — Qt emits it after run()
has returned). So: hold every thread in a set on the owner, and only drop it
in a slot connected to `finished`.
"""

from PyQt6.QtCore import QThread, pyqtSignal


def keep_alive(owner, thread):
    """Hold `thread` on `owner` until Qt says run() has actually finished.

    Lazily creates `owner._threads` (a set) the first time it's called.
    """
    threads = getattr(owner, "_threads", None)
    if threads is None:
        threads = set()
        owner._threads = threads
    threads.add(thread)
    thread.finished.connect(lambda t=thread: threads.discard(t))
    # Deliberately NO deleteLater here. The ViewModels keep their own
    # `self._thread` after a run ends and still ask it things — stop(),
    # pause(), stopAfter() and _load_project() all guard on isRunning().
    # Destroying the C++ object on `finished` makes every one of those raise
    # "wrapped C/C++ object has been deleted" once a run completes. Python's
    # own refcount frees the thread when the last reference goes.
    return thread


class _Job(QThread):
    """Runs a callable off the UI thread and reports (ok, message, result)."""

    done = pyqtSignal(bool, str, object)
    progress = pyqtSignal(object)

    def __init__(self, fn, wants_progress):
        super().__init__()
        self._fn = fn
        self._wants_progress = wants_progress

    def run(self):
        try:
            result = self._fn(self.progress.emit) if self._wants_progress \
                else self._fn()
            self.done.emit(True, "", result)
        except Exception as e:  # graceful degrade — never crash the UI
            self.done.emit(False, f"{type(e).__name__}: {e}", None)


def run_job(owner, fn, on_done, *, on_progress=None, label=None):
    """Run `fn` on a worker thread owned by `owner`.

    fn() -> result                 when on_progress is None
    fn(report) -> result           when on_progress is given; `report(value)`
                                    from the worker thread arrives as
                                    on_progress(value) on the owner's thread.
    on_done(ok, message, result) fires on the owner's thread when finished.
    Exceptions inside fn become on_done(False, "<Type>: <msg>", None).

    The thread is held on `owner` (see keep_alive) and released only once Qt
    emits `finished` — never from inside on_done/on_progress, which run
    while the worker's run() is still executing.
    """
    thread = _Job(fn, on_progress is not None)
    thread.done.connect(on_done)
    if on_progress is not None:
        thread.progress.connect(on_progress)
    keep_alive(owner, thread)
    thread.start()
    return thread


def bus_progress(key):
    """A `progress(bytes_done, bytes_total)` callback wired straight into the
    shared DownloadBus strip — for a worker fn whose progress doesn't come
    through tqdm (the local-dataset parse; see backend/local_dataset.py's own
    `progress` parameter). Honors the strip's Cancel button by raising
    DownloadCancelled, the same exception the tqdm hook raises, so a caller
    that already handles that message (new_project_vm's _set_error) needs
    nothing new for this source.

    Looks the bus up FRESH on every call (DownloadBus.shared()) rather than
    closing over an instance: `load_local_dataset` hands this straight to
    `Dataset.from_generator`, which fingerprints its generator by pickling its
    closure — and a QObject cannot be pickled. Closing over nothing but the
    (picklable) `key` string keeps that fingerprinting working.
    """
    bar_id = hash(key)   # _sample's bar-id slot is qlonglong, not a str

    def report(done, total):
        from ui.bridge.download_bus import DownloadBus, DownloadCancelled

        bus = DownloadBus.shared()
        if bus.cancelled:
            raise DownloadCancelled("Cancelled.")
        bus.report(bar_id, done, total)

    return report
