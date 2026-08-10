"""Text generation — the autoregressive sampling loop used by Inference.

One public function, `generate`. It takes an already-built model + tokenizer
(the Inference VM gets both out of the project's generated ``defs.py``) and
produces a continuation of the user's prompt, one token at a time.

How it works, in plain terms: the model only ever answers one question — "given
this text so far, what comes next?". So to write a sentence we ask it that
question, stick the answer on the end, and ask again, until we have enough words
or the model says "I'm done".

KV cache: once the model has looked at a token, it remembers what it computed
about that token (its "key/value" cache) so later steps don't have to re-read
it. Each step then only has to look at the newest token, instead of the whole
text so far — turning an O(n^2) loop into an O(n) one. Models that don't know
how to cache (e.g. in tests) fall back to the old re-read-everything behaviour
automatically.
"""

import inspect
from typing import Callable, Optional

import torch


def _crop(ids: list, ctx_len: int) -> list:
    """Keep only the last `ctx_len` tokens — the model cannot see further back."""
    return ids[-ctx_len:] if ctx_len and len(ids) > ctx_len else ids


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    ctx_len: Optional[int] = None,
    device=None,
    stop_event=None,
    on_token: Optional[Callable[[str], None]] = None,
    use_cache: bool = True,
) -> str:
    """Continue `prompt` and return the generated text (prompt NOT included).

    temperature: 0 (or less) = always take the most likely token; higher = more
        adventurous. top_k: only ever sample from the k most likely tokens
        (0 = no restriction).
    stop_event: a threading.Event — set it to cut generation short.
    on_token: called with each newly decoded piece of text, for live display.
    use_cache: let the model remember what it already computed instead of
        re-reading the whole text every step (much faster). Turned on by
        default; models that don't support it (older code, test doubles) are
        detected automatically and just run the old, slower way.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    if ctx_len is None:
        # The position-embedding table's size IS the context window.
        pos = getattr(model, 'pos_emb', None)
        ctx_len = int(getattr(pos, 'num_embeddings', 512) or 512)

    prompt_ids = list(tokenizer(prompt).get('input_ids', [])) if prompt else []
    if not prompt_ids:
        # Nothing to condition on — start from the beginning-of-text token so
        # the model still has a valid input to look at.
        bos = getattr(tokenizer, 'bos_token_id', None)
        prompt_ids = [bos if bos is not None else 0]

    # Padding means "nothing here", so a model that emits it has stopped saying
    # anything — treat it as an ending too. Without this, generation burns the
    # whole token budget on padding that decodes to an empty string, and the
    # output looks mysteriously truncated rather than finished.
    stop_ids = {i for i in (getattr(tokenizer, 'eos_token_id', None),
                            getattr(tokenizer, 'pad_token_id', None))
                if i is not None}
    ids = list(prompt_ids)
    new_ids = []
    emitted = ""

    # Work out ONCE (not per step) whether this model knows how to cache, and
    # what it calls the cache argument — the app's own models call it `past`,
    # the HuggingFace wrapper calls it `past_key_values`.
    cache_kw = None
    if use_cache:
        try:
            params = inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            params = {}
        if 'use_cache' in params:
            if 'past_key_values' in params:
                cache_kw = 'past_key_values'
            elif 'past' in params:
                cache_kw = 'past'

    past = None       # the model's cache from the previous step, or None
    cache_ids = []    # the exact tokens that cache currently represents

    for _ in range(max(0, int(max_new_tokens))):
        if stop_event is not None and stop_event.is_set():
            break

        window = _crop(ids, ctx_len)

        if cache_kw is not None and past is not None and window[:-1] == cache_ids:
            # The cache already covers everything except the token we just
            # picked — feed only that one new token.
            feed = window[-1:]
        else:
            # First step, or the sliding window just dropped an old token from
            # the front (see `_crop`). A dropped token means the cache's
            # positions no longer match reality, so throw it away and re-feed
            # the whole (cropped) window — exactly the old, uncached behaviour.
            # ponytail: ceiling is re-reading the full window every step once
            # text exceeds ctx_len; a ring-buffer cache with relative positions
            # would avoid that, not worth it at this app's context sizes.
            feed = window
            past = None

        inp = torch.tensor([feed], dtype=torch.long, device=device)
        if cache_kw is not None:
            logits, past = model(inp, use_cache=True, **{cache_kw: past})
        else:
            logits = model(inp)
        # Copy: `_crop` can hand back the same list object as `ids`, which
        # keeps growing — comparing against a live reference would make
        # every future step look "still cached" no matter what changed.
        cache_ids = list(window)

        # The model scores every possible next token at every position; only the
        # score at the LAST position is a prediction about what comes next.
        logits = logits[0, -1, :].float()

        if temperature and temperature > 0:
            logits = logits / float(temperature)
            if top_k and top_k > 0:
                k = min(int(top_k), logits.size(-1))
                cutoff = torch.topk(logits, k).values[-1]
                logits = logits.masked_fill(logits < cutoff, float('-inf'))
            probs = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        else:
            next_id = int(torch.argmax(logits).item())

        if next_id in stop_ids:
            break

        ids.append(next_id)
        new_ids.append(next_id)

        # Decode the whole continuation each step and emit only what is new.
        # Decoding one id at a time would split multi-token words into garbage,
        # because a single BPE piece is not always printable on its own.
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        if on_token is not None and len(text) > len(emitted):
            on_token(text[len(emitted):])
        emitted = text

    return emitted
