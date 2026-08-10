"""The offline flag is global; these are the two ways it used to go wrong."""

import threading

import datasets
import huggingface_hub

from backend import hf_mode


def _flags():
    return (datasets.config.HF_HUB_OFFLINE, huggingface_hub.constants.HF_HUB_OFFLINE)


def test_offline_restores_a_false_flag():
    assert _flags() == (False, False)
    with hf_mode.offline():
        assert _flags() == (True, True)
    assert _flags() == (False, False)


def test_nesting_never_leaves_it_stuck_offline():
    """The old bug: an inner probe saved 'offline' and restored it on exit."""
    with hf_mode.offline():
        with hf_mode.offline():
            pass
        assert _flags() == (True, True)
    assert _flags() == (False, False)


def test_a_probe_cannot_go_offline_during_a_download():
    """A download holds the lock, so a concurrent probe queues instead of
    flipping the flag underneath it (the OfflineModeIsEnabled crash)."""
    seen = []
    probing = threading.Event()

    def probe():
        probing.set()
        with hf_mode.offline():
            pass

    with hf_mode.online():
        t = threading.Thread(target=probe)
        t.start()
        probing.wait(timeout=2)
        t.join(timeout=0.5)          # must NOT finish — it's blocked on the lock
        seen.append(_flags())        # still online for the whole download
    t.join(timeout=2)

    assert seen == [(False, False)]
    assert _flags() == (False, False)
