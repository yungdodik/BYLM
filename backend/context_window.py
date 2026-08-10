"""
Context window sizing: measures the longest example in a project's
preprocessed dataset (in tokens) and derives the smallest training context
window that truncates nothing.

Two pure functions, no Qt:
- measure_max_tokens: scans the dataset with the project's own tokenizer.
- suggest_window: rounds that measurement up to the "fit to my data" value.
"""

from typing import Optional

_BATCH_SIZE = 256


def measure_max_tokens(project_path: str, cap: int = 10_000) -> dict:
    """Scan up to `cap` rows of the project's preprocessed dataset and
    return the longest row's true token count under the project's tokenizer.

    Returns {'max_tokens', 'scanned', 'total_rows', 'capped'} on success,
    or {'error': '<plain-language sentence>'} — never raises.
    """
    try:
        from backend.tokenizer_manager import load_tokenizer_from_project
        try:
            tokenizer = load_tokenizer_from_project(project_path)
        except FileNotFoundError as e:
            return {'error': str(e)}

        from backend import prepared_dataset
        try:
            ds = prepared_dataset.load(project_path)
        except FileNotFoundError as e:
            return {'error': str(e)}

        total_rows = len(ds)
        if total_rows == 0:
            return {'error': "This dataset is empty, so there's nothing to measure."}

        scanned = min(cap, total_rows)
        max_tokens = 0
        for start in range(0, scanned, _BATCH_SIZE):
            end = min(start + _BATCH_SIZE, scanned)
            texts = [t for t in ds.select(range(start, end))['text']
                     if isinstance(t, str) and t.strip()]
            if not texts:
                continue
            # Default add_special_tokens (do NOT pass the arg) — must match
            # what the real training collate does in defs_tail.py, or this
            # undercounts on any tokenizer that adds BOS/EOS.
            enc = tokenizer(texts)
            for ids in enc['input_ids']:
                if len(ids) > max_tokens:
                    max_tokens = len(ids)

        return {
            'max_tokens': max_tokens,
            'scanned': scanned,
            'total_rows': total_rows,
            'capped': total_rows > cap,
        }
    except Exception:
        return {'error': "Couldn't read this project's dataset or tokenizer to measure it."}


def suggest_window(max_tokens: int, max_context: Optional[int] = None) -> dict:
    """Smallest multiple of 128 (floor 128) that fits `max_tokens`, capped
    at `max_context` if given.

    Deliberately uses max_tokens, not max_tokens - 1: an instruction row has
    an EOS token appended by the training collate that isn't in the text
    this function measures, so the true requirement is CTX_LEN = max_tokens.
    See docs/changelog.md v0.19.0-alpha.
    """
    required = max(128, -(-max_tokens // 128) * 128)  # ceil to multiple of 128
    if max_context is not None and required > max_context:
        return {'value': max_context, 'truncates': True}
    return {'value': required, 'truncates': False}
