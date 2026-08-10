"""Unit tests for backend.text_generator.generate.

A real trained model is not needed (and would make these slow and random): a
fake model that always predicts "the token after the last one" makes every
assertion exact.
"""

import sys
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.text_generator import generate  # noqa: E402

VOCAB = "abcde"          # id == index; 'e' (4) doubles as the end-of-text token


class FakeTokenizer:
    """Character-level stand-in for a HuggingFace tokenizer."""

    bos_token_id = 0
    eos_token_id = None   # overridden per-test
    pad_token_id = None   # overridden per-test

    def __call__(self, text):
        return {"input_ids": [VOCAB.index(c) for c in text if c in VOCAB]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(VOCAB[i] for i in ids)


class FakeModel(torch.nn.Module):
    """Predicts (last_token + 1) % vocab, deterministically."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.seen_lengths = []

    def forward(self, input_ids, labels=None):
        B, T = input_ids.shape
        self.seen_lengths.append(T)
        logits = torch.full((B, T, len(VOCAB)), -10.0)
        nxt = (int(input_ids[0, -1].item()) + 1) % len(VOCAB)
        logits[0, -1, nxt] = 10.0
        return logits


class CachedFakeModel(torch.nn.Module):
    """Same predictions as FakeModel, but implements the KV-cache contract:
    forward(input_ids, past=None, labels=None, use_cache=False). `past` here
    is just an int — how many tokens the cache already represents — since
    this fake's prediction only ever looks at the newest token anyway; a real
    model's cache holds actual key/value tensors."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.seen_lengths = []
        self.context_sizes = []  # past length + new tokens, for this call

    def forward(self, input_ids, past=None, labels=None, use_cache=False):
        B, T = input_ids.shape
        self.seen_lengths.append(T)
        past_len = past if past is not None else 0
        total = past_len + T
        self.context_sizes.append(total)
        logits = torch.full((B, T, len(VOCAB)), -10.0)
        nxt = (int(input_ids[0, -1].item()) + 1) % len(VOCAB)
        logits[0, -1, nxt] = 10.0
        if use_cache:
            return logits, total
        return logits


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def tok():
    return FakeTokenizer()


def test_greedy_is_deterministic(model, tok):
    # 'a' (0) -> b, c, d, e ... temperature 0 == always the most likely token.
    assert generate(model, tok, "a", max_new_tokens=4, temperature=0.0) == "bcde"


def test_stops_at_end_of_text(model, tok):
    tok.eos_token_id = 4          # 'e'
    # b, c, d, then 'e' is the stop token -> not emitted, generation ends.
    assert generate(model, tok, "a", max_new_tokens=20, temperature=0.0) == "bcd"


def test_stops_on_padding(model, tok):
    """Padding decodes to an empty string, so without this the loop spends the
    whole budget emitting invisible tokens and the output looks truncated for
    no visible reason. Seen for real: 60 steps, 55 of them [PAD]."""
    tok.pad_token_id = 3          # 'd'
    assert generate(model, tok, "a", max_new_tokens=20, temperature=0.0) == "bc"


def test_respects_max_new_tokens(model, tok):
    assert len(generate(model, tok, "a", max_new_tokens=2, temperature=0.0)) == 2
    assert generate(model, tok, "a", max_new_tokens=0, temperature=0.0) == ""


def test_stop_event_cuts_generation_short(model, tok):
    ev = threading.Event()
    ev.set()
    assert generate(model, tok, "a", max_new_tokens=10, temperature=0.0,
                    stop_event=ev) == ""


def test_streamed_pieces_rebuild_the_result(model, tok):
    pieces = []
    out = generate(model, tok, "a", max_new_tokens=3, temperature=0.0,
                   on_token=pieces.append)
    assert "".join(pieces) == out, "streamed text must equal the returned text"


def test_context_window_is_never_exceeded(model, tok):
    generate(model, tok, "abcd", max_new_tokens=6, temperature=0.0, ctx_len=3)
    assert max(model.seen_lengths) <= 3


def test_empty_prompt_still_generates(model, tok):
    # No prompt -> seed with the beginning-of-text token rather than crashing
    # on an empty tensor.
    assert generate(model, tok, "", max_new_tokens=2, temperature=0.0) == "bc"


def test_sampling_stays_inside_top_k(model, tok):
    # The fake model gives one token an overwhelming score, so even with
    # temperature on, top-k=1 must reproduce the greedy answer.
    assert generate(model, tok, "a", max_new_tokens=3, temperature=1.0,
                    top_k=1) == "bcd"


def test_cached_output_matches_uncached(tok):
    # Same prompt, same fake model logic — caching must not change the answer.
    cached = generate(CachedFakeModel(), tok, "abc", max_new_tokens=4,
                       temperature=0.0, use_cache=True)
    uncached = generate(CachedFakeModel(), tok, "abc", max_new_tokens=4,
                        temperature=0.0, use_cache=False)
    assert cached == uncached


def test_cached_run_feeds_one_new_token_per_step(tok):
    m = CachedFakeModel()
    generate(m, tok, "abc", max_new_tokens=4, temperature=0.0, use_cache=True)
    # First call sees the whole 3-token prompt window; every call after that
    # (the cache is still valid, no sliding) sees only the one new token.
    assert m.seen_lengths[0] == 3
    assert m.seen_lengths[1:] == [1] * (len(m.seen_lengths) - 1)


def test_cached_context_window_is_never_exceeded(tok):
    m = CachedFakeModel()
    generate(m, tok, "abcd", max_new_tokens=6, temperature=0.0, use_cache=True,
              ctx_len=3)
    # Whether served from cache or re-fed after a slide, the model must never
    # be asked to look at more than ctx_len tokens' worth of context.
    assert max(m.context_sizes) <= 3
