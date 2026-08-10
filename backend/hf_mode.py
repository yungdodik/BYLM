"""hf_mode.py — the ONE place that flips HuggingFace between offline and online.

Offline mode is a process-global flag (`datasets.config.HF_HUB_OFFLINE` and
`huggingface_hub.constants.HF_HUB_OFFLINE`), not a per-call argument. The app
turns it on so a cache probe can never start a download — but probes and real
downloads run on different worker threads at the same time (the wizard previews
the selected dataset while Next downloads it). Two threads owning one global
flag produced both bugs seen in the UI:

  * a probe flipped the flag to offline mid-download -> "ConnectionError:
    Couldn't reach 'OpenAssistant/oasst1' on the Hub (OfflineModeIsEnabled)";
  * two probes interleaved, the inner one saved "offline" as the value to
    restore, and the flag stayed offline for the rest of the session -> every
    later download failed the same way, including GPT-2 in a different module.

So: one re-entrant lock, held for the whole offline probe AND for the whole
download, and the flag is always restored to what the block itself saw on entry.
Probes and downloads therefore never overlap — they queue.
"""

import threading
from contextlib import contextmanager

# ponytail: one global lock, because the flag it guards is global too. It
# serializes dataset probes against downloads (both are already slow, threaded
# work). Per-repo locks only if two different downloads ever need to overlap.
_LOCK = threading.RLock()


def _flags():
    """The (module, attribute-holder) pairs that carry the offline flag."""
    holders = []
    try:
        import datasets as _ds
        holders.append(_ds.config)
    except Exception:
        pass
    try:
        import huggingface_hub as _hf
        holders.append(_hf.constants)
    except Exception:
        pass
    return holders


@contextmanager
def _mode(offline: bool):
    with _LOCK:
        holders = _flags()
        previous = [getattr(h, 'HF_HUB_OFFLINE', False) for h in holders]
        for h in holders:
            try:
                h.HF_HUB_OFFLINE = offline
            except Exception:
                pass
        try:
            yield
        finally:
            # Unconditional restore. The old code skipped the restore when the
            # saved value was None, which is exactly how the flag got stuck on.
            for h, prev in zip(holders, previous):
                try:
                    h.HF_HUB_OFFLINE = prev
                except Exception:
                    pass


def offline():
    """Cache-only: any missing file raises instead of being downloaded."""
    return _mode(True)


def online():
    """Downloads allowed, and no concurrent probe can switch them off."""
    return _mode(False)
