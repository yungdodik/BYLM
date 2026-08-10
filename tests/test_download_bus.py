"""DownloadBus: aggregates byte counters, cancels a download, hides when idle."""

import io

import pytest
from tqdm import std as tqdm_std

from ui.bridge.download_bus import DownloadBus, DownloadCancelled

MB = 1024 ** 2


@pytest.fixture
def bus():
    """An installed bus, with tqdm put back exactly as it was afterwards."""
    init, update = tqdm_std.tqdm.__init__, tqdm_std.tqdm.update
    yield DownloadBus().install()
    tqdm_std.tqdm.__init__, tqdm_std.tqdm.update = init, update


def test_aggregates_and_resets():
    b = DownloadBus()
    assert not b.active and b.label == ""

    # Two files downloading at once -> one combined bar.
    b._on_sample(1, 25 * MB, 100 * MB)
    b._on_sample(2, 0, 100 * MB)
    assert b.active
    assert abs(b.progress - 0.125) < 1e-6
    assert "12%" in b.label

    b._on_sample(2, 100 * MB, 100 * MB)
    b._on_sample(1, 100 * MB, 100 * MB)
    assert b.progress == 1.0

    b._reset()          # the hide timer's job, called directly (no event loop)
    assert not b.active and b.progress == 0.0


def test_byte_bars_report_even_with_no_terminal(bus):
    """The bug that made the strip sit at zero: a tqdm bar with nothing to draw
    on disables itself, and a disabled bar never advances `n`. install() forces
    byte bars on, so `disable=True` here must be overridden."""
    with tqdm_std.tqdm(total=200 * MB, unit="B", disable=True) as bar:
        bar.update(50 * MB)
    assert bus.progress == 0.25

    # A non-byte bar (e.g. training steps) must not touch the strip.
    bus._reset()
    with tqdm_std.tqdm(total=10, unit="it", file=io.StringIO()) as bar:
        bar.update(5)
    assert not bus.active


def test_multi_gigabyte_totals_survive_the_signal(bus):
    """GPT-2 Large is 3GB. Sent over a 32-bit `int` signal that total arrived as
    -1073741824, so `active` stayed False and the strip never showed."""
    big = 3 * 1024 ** 3
    received = []
    bus._sample.connect(lambda k, d, t: received.append((d, t)))
    with tqdm_std.tqdm(total=big, unit="B", file=io.StringIO()) as bar:
        bar.update(big // 2)
    assert received == [(big // 2, big)]
    assert bus.active and bus.progress == 0.5


def test_tiny_files_are_ignored(bus):
    """Config JSONs finish instantly and used to flash the strip to 100%."""
    with tqdm_std.tqdm(total=900, unit="B", file=io.StringIO()) as bar:
        bar.update(900)
    assert not bus.active


def test_verb_is_settable_and_resets_on_reset():
    """label() hardcoded "Downloading"; the local-dataset job needs "Reading"
    instead, and a later Hub download must not inherit it."""
    b = DownloadBus()
    assert b._verb == "Downloading"
    b.set_verb("Reading")
    b._on_sample(1, 25 * MB, 100 * MB)
    assert b.label.startswith("Reading 25%")

    b._reset()
    assert b._verb == "Downloading"
    b._on_sample(1, 10 * MB, 100 * MB)
    assert b.label.startswith("Downloading 10%")


def test_report_reaches_label_like_a_tqdm_sample():
    """report() is the non-tqdm entry point (the local-dataset parse) — same
    aggregation path as the patched tqdm hook."""
    b = DownloadBus()
    b.report(1, 50 * MB, 200 * MB)   # bar id is qlonglong, not a str
    assert b.active and b.progress == 0.25


def test_cancelled_is_a_plain_read_of_the_cancel_flag():
    b = DownloadBus()
    b._on_sample(1, MB, 10 * MB)
    assert b.cancelled is False
    b.cancel()
    assert b.cancelled is True


def test_shared_returns_the_same_instance():
    DownloadBus._shared = None
    try:
        first = DownloadBus.shared()
        assert DownloadBus.shared() is first
    finally:
        DownloadBus._shared = None


def test_cancel_raises_on_the_downloading_thread(bus):
    with tqdm_std.tqdm(total=200 * MB, unit="B", file=io.StringIO()) as bar:
        bar.update(50 * MB)
        assert bus.active
        bus.cancel()
        assert not bus.active            # strip goes immediately
        with pytest.raises(DownloadCancelled):
            bar.update(MB)               # what actually kills the download
    bus._reset()
    assert not bus._cancel               # a later download isn't pre-cancelled
    # False = nothing was downloading, so app shutdown skips waiting on threads.
    assert bus.cancel() is False
