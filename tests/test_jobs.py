"""jobs.run_job / keep_alive — the one home for "run this off the UI thread".

The rule under test is the one in CLAUDE.md: a QThread must outlive its own
run(). These are the two ways it has actually been broken here.
"""
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QCoreApplication, QObject  # noqa: E402

from ui.bridge.jobs import keep_alive, run_job, bus_progress  # noqa: E402
from ui.bridge.download_bus import DownloadBus, DownloadCancelled  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QCoreApplication.instance() or QCoreApplication(sys.argv[:1])


def _pump(app, predicate, timeout=10):
    t0 = time.time()
    while not predicate() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return predicate()


def test_result_and_release(app):
    owner = QObject()
    seen = []
    thread = run_job(owner, lambda: 42, lambda ok, msg, res: seen.append((ok, msg, res)))

    assert _pump(app, lambda: bool(seen)), "job never reported back"
    assert seen == [(True, "", 42)]
    # Held while running, dropped once Qt says run() returned.
    assert _pump(app, lambda: thread not in owner._threads), \
        "finished thread was never released"


def test_a_finished_thread_is_still_usable(app):
    """The ViewModels keep self._thread after a run ends: stop(), pause(),
    stopAfter() and _load_project() all call isRunning() on it. Destroying the
    thread on `finished` (deleteLater) makes every one of those raise
    "wrapped C/C++ object has been deleted" the moment a run completes.
    """
    owner = QObject()
    done = []
    thread = run_job(owner, lambda: "ok", lambda ok, msg, res: done.append(res))
    assert _pump(app, lambda: bool(done))

    # Give the event loop plenty of chances to process a deferred delete.
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)

    assert thread.isRunning() is False   # must not raise RuntimeError


def test_failure_becomes_a_message_not_a_crash(app):
    owner = QObject()
    seen = []

    def boom():
        raise ValueError("no dataset")

    run_job(owner, boom, lambda ok, msg, res: seen.append((ok, msg, res)))
    assert _pump(app, lambda: bool(seen))
    ok, msg, res = seen[0]
    assert ok is False and res is None
    assert "no dataset" in msg


def test_progress_reaches_the_owner(app):
    owner = QObject()
    ticks, done = [], []
    run_job(owner, lambda report: [report(i) for i in range(3)] and "fin",
            lambda ok, msg, res: done.append(res),
            on_progress=ticks.append)

    assert _pump(app, lambda: bool(done))
    assert ticks == [0, 1, 2]


def test_bus_progress_reports_and_honors_cancel():
    """Looks the bus up fresh each call (DownloadBus.shared()) rather than
    closing over an instance — see bus_progress's docstring for why: the
    closure has to stay picklable for Dataset.from_generator's fingerprint."""
    DownloadBus._shared = None
    try:
        report = bus_progress("local_dataset")
        received = []
        DownloadBus.shared()._sample.connect(
            lambda k, d, t: received.append((k, d, t)))

        report(10, 100)
        report(20, 100)
        bar_id = hash("local_dataset")
        assert received == [(bar_id, 10, 100), (bar_id, 20, 100)]

        DownloadBus.shared().cancel()   # sets the cancel flag immediately
        with pytest.raises(DownloadCancelled):
            report(30, 100)
    finally:
        DownloadBus._shared = None


def test_keep_alive_holds_every_thread_not_just_the_last(app):
    """A second request must not overwrite — and free — the first one mid-run."""
    owner = QObject()
    done = []
    threads = [run_job(owner, lambda: time.sleep(0.05),
                       lambda ok, msg, res: done.append(ok)) for _ in range(3)]

    assert len(owner._threads) == 3, "an in-flight thread was dropped"
    assert _pump(app, lambda: len(done) == 3)
    assert _pump(app, lambda: not owner._threads)
    assert all(threads)
