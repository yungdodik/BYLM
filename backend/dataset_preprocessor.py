"""
Dataset preprocessing utilities for text cleaning and transformation.
"""
import html
import re
import unicodedata
from typing import Dict, List, Optional

# Column names that hold a WHOLE example on their own, best first. Everything
# downstream (tokenizer training, the generated defs.py collate) expects a
# column literally called 'text', so a dataset is normalized to that ONCE, on
# the way in — see ensure_text_column.
#
# 'instruction'/'input'/'output' are deliberately NOT here: they are the three
# PARTS of one instruction example (dolly, alpaca-cleaned), so letting
# 'instruction' win outright trained the model on the questions and threw away
# every answer — silently, since nothing errors. They still get picked up by
# the join path below, which keeps the whole row.
TEXT_COLUMN_CANDIDATES = ('text', 'content', 'sentence', 'document', 'article')

# Instruction-dataset column names, checked by NAME rather than position — the
# join fallback below used to take columns in the dataset's own declared
# order, which put yahma/alpaca-cleaned's answer ('output') before its
# question ('instruction') and trained a model that asks questions instead of
# answering them.
_PROMPT_COLS = ('instruction', 'prompt', 'question')
_ANSWER_COLS = ('output', 'response', 'answer', 'completion')
_CONTEXT_COLS = ('input', 'context')

# Under this many characters per row a column is a name, an id or a label
# ('HumanEval/0', 'mean', 'python'), not something to learn to write.
_ID_LIKE_CHARS = 20

# No newline: tidy_whitespace (on by default) runs on the saved 'text' field
# AFTER the join, and a stray blank-line collapse would land wrong across a
# newline-based template. format_instruct already collapses every field
# itself (see below), so the instruction prefix is newline-free before any
# preprocessing option ever touches it. Inference (which never runs
# preprocessing) must build the identical prefix, so the template has to
# already be newline-free to agree with itself.
RESPONSE_MARKER = '### Response:'


def is_text(feature) -> bool:
    """Is this column writing? Both plain strings and the 'long string'
    variant HuggingFace uses for big documents count.

    THE schema predicate, and it lives here because the offline preprocessing
    path is what depends on it — `ensure_text_column` and `guess_columns`
    below, plus `dataset_search` for a dataset nobody has downloaded yet. It
    used to live in dataset_search (a live-Hub-search module) and be imported
    inside functions here to dodge the resulting cycle.

    A datasets-server column arrives as a plain dict ({"dtype": "string",
    "_type": "Value"}) rather than a Feature object, so both are read the same
    way. Anything else — a LIST feature (a nested/sequence column such as a
    chat log), None — has no dtype and is not text.
    """
    dtype = feature.get('dtype') if isinstance(feature, dict) else getattr(feature, 'dtype', '')
    return 'string' in str(dtype).lower()


def has_text(value) -> bool:
    """Is there anything to train on in this row? THE row-emptiness rule.

    One definition, so the preview, the forced `drop_empty_rows` filter and
    the guard in the generated defs.py cannot disagree about what "empty"
    means — they did: this one used to stringify first, so a numeric cell read
    as text while the generated file dropped it.
    """
    return isinstance(value, str) and bool(value.strip())


def format_instruct(instruction: str, context: str = '', answer: str = '') -> str:
    """The one instruction-template formatter — used both to build the saved
    'text' column and (at inference) to wrap the user's question.

    Called with no answer, this returns exactly the prompt half, ending in
    RESPONSE_MARKER + ' '. That prefix property is the training/inference
    contract: what inference sends the model is byte-for-byte the start of
    what training saw, so the model recognizes it as "now answer".

    Every field is whitespace-collapsed on the way in, and that is what keeps
    the contract true. A question typed on the Inference page never passes
    through the preprocessing menu, so collapsing here — independent of
    whatever cleaners are switched on for the saved dataset — is what keeps
    both sides building the same prefix.
    """
    def _flat(value):
        return re.sub(r'\s+', ' ', str(value or '')).strip()

    text = f"### Instruction: {_flat(instruction)} "
    if _flat(context):
        text += f"### Input: {_flat(context)} "
    text += f"{RESPONSE_MARKER} "
    if _flat(answer):
        text += _flat(answer)
    return text


def _column_text_size(dataset, column: str, sample: int = 100) -> float:
    """Average characters per row in `column` over the first `sample` rows.

    0.0 means the column holds no usable text. The number also separates a
    column of writing from a column of identifiers ('HumanEval/0'), which is
    what picks the right column when none is called a familiar name.

    Handles a plain string column and a list-of-strings column (chat turns)
    alike, joining the list for sizing purposes only — the real join into a
    single string happens later, once a column is actually chosen.
    """
    n = min(sample, len(dataset))
    if n == 0:
        return 0.0
    values = dataset.select(range(n))[column]
    lengths = []
    for v in values:
        if isinstance(v, str):
            if v.strip():
                lengths.append(len(v.strip()))
        elif isinstance(v, list):
            joined = '\n'.join(s for s in v if isinstance(s, str) and s.strip())
            if joined:
                lengths.append(len(joined))
    return sum(lengths) / n if lengths else 0.0


def choose_columns(columns, size) -> dict:
    """THE column rule, over nothing but a list of names and a size lookup.

    `size(column)` returns roughly how much writing that column holds — an
    average over the dataset's rows when there is a dataset (guess_columns
    below), or the length of the one sample value datasets-server hands back
    for a Hub dataset nobody has downloaded yet (dataset_choice.
    guess_from_names). The rule itself is name evidence first, size only to
    tell writing from an id/label column, and it must be ONE rule: two copies
    of it prefilled the picker differently before and after Next.

    Returns the choice shape `ensure_text_column(dataset, choice)` accepts and
    `config.json`'s `dataset_columns` holds — no third format.
    """
    chosen = next((c for c in TEXT_COLUMN_CANDIDATES
                   if c in columns and size(c)), None)
    if chosen:
        return {'mode': 'plain', 'columns': [chosen]}

    # Instruction-shaped dataset (dolly: instruction/context/response;
    # alpaca-cleaned: output/input/instruction): a prompt-ish AND an
    # answer-ish column both present, found by name so column order in the
    # dataset's own dict can't matter. Anything lacking one of the two (e.g.
    # openai_humaneval's 'prompt' with no answer column) falls through to the
    # join below, unchanged.
    prompt_c = next((c for c in _PROMPT_COLS if c in columns and size(c)), None)
    answer_c = next((c for c in _ANSWER_COLS if c in columns and size(c)), None)
    if prompt_c and answer_c:
        context_c = next((c for c in _CONTEXT_COLS if c in columns), None)
        return {'mode': 'instruct', 'prompt': prompt_c, 'context': context_c,
                'answer': answer_c}

    # Nothing familiar (openai_humaneval: task_id, prompt, canonical_solution,
    # test, entry_point). Taking one column means guessing which one the user
    # meant to train on, and every guess loses the rest of the row — so keep
    # them all, joined, minus the short ones that are ids and labels rather
    # than writing.
    keep = [c for c in columns if size(c) >= _ID_LIKE_CHARS]
    if not keep and any(size(c) for c in columns):
        keep = [max(columns, key=size)]   # all short, but something is there
    return {'mode': 'plain', 'columns': keep}   # keep == [] means "nothing found"


def guess_columns(features_or_dataset) -> dict:
    """Guess how a dataset's columns map to training text.

    Returns a choice in exactly the shape `ensure_text_column(dataset,
    choice)` accepts, and `config.json`'s `dataset_columns` holds — same
    value in both places, no third format:

        {'mode': 'plain', 'columns': [...]}
        {'mode': 'instruct', 'prompt': ..., 'context': ..., 'answer': ...}

    Extracted out of ensure_text_column so the column-choice UI can show the
    guess before committing to it, instead of it being a side effect of
    loading. What it decides is unchanged: name evidence only, sizes only to
    tell writing from an id/label column, never a fresh statistical scan.
    """
    if hasattr(features_or_dataset, 'items'):   # DatasetDict -- guess off the first split
        features_or_dataset = next(iter(features_or_dataset.values()))
    dataset = features_or_dataset

    columns = list(dataset.column_names)
    # A column of writing can also arrive as a LIST of strings per row (chat
    # turns, multi-sentence fields) — counted as text-ish here too; the real
    # join into one string per row happens in ensure_text_column.
    list_cols = [c for c in columns
                 if is_text(getattr(dataset.features.get(c), 'feature', None))]
    strings = [c for c in columns if is_text(dataset.features.get(c))] + list_cols

    # Cached: choose_columns asks for the same column's size several times and
    # each miss scans 100 rows.
    sizes = {}

    def size(c):
        if c not in sizes:
            sizes[c] = _column_text_size(dataset, c)
        return sizes[c]

    return choose_columns(strings, size)


def ensure_text_column(dataset, choice: Optional[dict] = None):
    """Return `dataset` with its training text in a column named 'text'.

    `choice` is exactly what `guess_columns` returns and `config.json`'s
    `dataset_columns` holds. Passing None guesses (today's behaviour,
    unchanged); every dataset — Hub, local, catalog — still funnels through
    this one function, guessed or picked.

    Raises ValueError (plain language, safe to show a user) when there is no
    usable text — never returns an empty or one-row dataset instead.
    """
    if hasattr(dataset, 'items'):        # DatasetDict — normalize every split
        from datasets import DatasetDict
        return DatasetDict({k: ensure_text_column(v, choice) for k, v in dataset.items()})

    columns = list(dataset.column_names)
    # Join list-of-strings columns into real strings up front (chat turns,
    # multi-sentence fields), so a 'plain' choice naming one of them — guessed
    # or picked — can be treated like any other text column below. A list of
    # *dicts* (role/content chat logs) isn't handled — no reliable key name
    # across datasets — so it falls through to the "no text column" checks.
    list_cols = [c for c in columns
                 if is_text(getattr(dataset.features.get(c), 'feature', None))]
    if list_cols:
        dataset = dataset.map(lambda ex: {c: '\n'.join(
            s for s in (ex[c] or []) if isinstance(s, str) and s.strip())
            for c in list_cols})
        columns = list(dataset.column_names)

    picked = choice if choice is not None else guess_columns(dataset)

    if picked.get('mode') == 'instruct':
        prompt_c = picked['prompt']
        context_c = picked.get('context')
        answer_c = picked['answer']
        result = _as_instruct_text(dataset, prompt_c, context_c, answer_c)
        if len(result) == 0:
            # _as_instruct_text drops every row whose answer is blank; if
            # that emptied the dataset, name the column rather than handing
            # back a silently empty training set.
            raise ValueError(
                f"Every row's answer column, **{answer_c}**, is blank, so "
                "there is nothing to train on. Pick a different column for "
                "the answer."
            )
        return result

    keep = picked.get('columns') or []
    if not keep:
        if choice is not None:
            raise ValueError(
                "The column you picked has no writing in it — pick a "
                "different column."
            )
        if 'text' in columns and not is_text(dataset.features.get('text')):
            # Don't say "no column with text" when one is right there named
            # 'text' — say what's actually wrong with it instead.
            raise ValueError(
                "This dataset has a column named 'text', but it holds "
                f"{_describe_feature(dataset.features.get('text'))}, not plain "
                "writing, so there is nothing to train on. Pick a different dataset."
            )
        raise ValueError(
            "This dataset has no column with text in it, so there is nothing to "
            f"train on. Its columns are: {', '.join(columns) or '(none)'}. "
            "Pick a different dataset, or one whose text column is named 'text'."
        )

    result = _as_text_column(dataset, keep)
    if choice is not None and not _column_text_size(result, 'text'):
        # A choice the user picked resolved to nothing but blanks — tell them
        # which column, not "pick a different dataset" (they already picked
        # the column, on this dataset).
        col_label = keep[0] if len(keep) == 1 else ', '.join(keep)
        raise ValueError(
            f"The column you picked, **{col_label}**, has no writing in it "
            "— pick a different column."
        )
    return result


def _describe_feature(feature) -> str:
    """Plain-language name for what a column actually holds, for the
    "named 'text' but unusable" error message."""
    if getattr(feature, 'feature', None) is not None:
        return "lists of values"
    dtype = str(getattr(feature, 'dtype', '')).lower()
    if 'int' in dtype or 'float' in dtype or 'bool' in dtype:
        return "numbers"
    return "something other than plain writing"


def _as_text_column(dataset, sources: list):
    """Put `sources` (one column, or several joined per row) in 'text'."""
    if sources == ['text']:
        return dataset
    missing = [c for c in sources if c not in dataset.column_names]
    if missing:
        # A choice made on a different dataset (or on columns this one didn't
        # keep) would otherwise surface as datasets' own "Original column name
        # body not in the dataset" — true, unreadable, and it names no way out.
        raise ValueError(
            f"This dataset has no column called **{missing[0]}** to train on. "
            "Pick a column from this dataset."
        )
    if 'text' in dataset.column_names:   # an unusable 'text' column is in the way
        dataset = dataset.remove_columns('text')
    if len(sources) == 1:
        return dataset.rename_column(sources[0], 'text')
    return dataset.map(lambda ex: {'text': '\n\n'.join(
        ex[c].strip() for c in sources if isinstance(ex[c], str) and ex[c].strip())})


def _as_instruct_text(dataset, prompt_c: str, context_c, answer_c: str):
    """Build 'text' from separate instruction/context/answer columns via
    format_instruct — the one newline-free template shared with inference.

    Drops rows with a blank answer first: kept, they would save as an
    all-prompt row, the exact NaN-guard case _collate has to clamp around.
    """
    if 'text' in dataset.column_names:   # an unusable pre-existing 'text' column is in the way
        dataset = dataset.remove_columns('text')
    dataset = dataset.filter(
        lambda ex: isinstance(ex.get(answer_c), str) and ex[answer_c].strip())

    def _build(ex):
        ctx = ex.get(context_c) if context_c else None
        return {'text': format_instruct(
            ex[prompt_c], ctx if isinstance(ctx, str) else '', ex[answer_c])}

    return dataset.map(_build)


# The nine-operation preprocessing menu. Declaration order IS pipeline order
# and render order — that identity is the whole fix for what used to be an
# accident of checkbox declaration (stripping HTML after collapsing
# whitespace was reachable). Cleaners run first so filters judge cleaned
# text; dedup runs last of all so cleaning collapses near-duplicates into
# exact ones before it counts them. drop_empty_rows is NOT in this list — it
# is a correctness guard (an empty row survives to training as an
# all-padding, NaN-loss row), not a preference, so preprocess_dataset runs it
# unconditionally, last, regardless of what's requested.
PREPROCESS_OPTIONS = [
    {'name': 'remove_matches', 'kind': 'clean',
     'label': 'Remove text that matches a pattern', 'default': False},
    {'name': 'strip_html', 'kind': 'clean',
     'label': 'Remove HTML tags and web codes', 'default': True},
    {'name': 'strip_control_chars', 'kind': 'clean',
     'label': 'Remove invisible characters', 'default': True},
    {'name': 'normalize_unicode', 'kind': 'clean',
     'label': 'Make accents and symbols consistent (NFC)', 'default': True},
    {'name': 'tidy_whitespace', 'kind': 'clean',
     'label': 'Tidy up spacing (keeps paragraphs)', 'default': True},
    {'name': 'remove_urls', 'kind': 'clean',
     'label': 'Remove web addresses', 'default': False},
    {'name': 'lowercase', 'kind': 'clean',
     'label': 'Make everything lowercase', 'default': False},
    {'name': 'remove_duplicates', 'kind': 'filter',
     'label': 'Remove rows that repeat exactly', 'default': True},
]

# ------------------------------------------------------------------
# The nine operations, plus the runner that applies them.
#
# Plain module functions: `_METHODS` (at the bottom) is the name->function
# table preprocess_dataset and preview_preprocessing dispatch through. A saved
# project stores operation NAMES, so the lookup has to happen by string
# somewhere; this is that somewhere.
# ------------------------------------------------------------------


def get_preprocessing_options() -> List[Dict]:
    """The fixed nine-operation menu (spec §6.1). One menu for every
    dataset — BYLM cannot know a folder is "code" without guessing, and
    mixed folders are explicitly allowed, so a per-type menu has no
    reliable trigger."""
    return PREPROCESS_OPTIONS


def preprocess_dataset(dataset, methods: list, project_path: str,
                       progress_callback=None, regex: str = ''):
    """
    Apply preprocessing methods to dataset, in the order given.

    Args:
        dataset: Dataset to preprocess
        methods: List of preprocessing method names to apply
        project_path: Where to save preprocessed data (unused here, kept
            for signature compatibility with callers)
        progress_callback: Progress updates
        regex: The pattern for remove_matches, if requested

    A 'clean' method runs per-row over every known text field via .map;
    a 'filter' method takes the whole dataset and returns a (possibly
    shorter) one, same shape remove_duplicates already had. That kind
    split is the fix for a bug that made remove_duplicates unreachable:
    the old loop was string->string over every method, so a
    dataset->dataset method never got called right.

    drop_empty_rows always runs last, whether or not the caller asked
    for it — see the PREPROCESS_OPTIONS comment.
    """
    kinds = {opt['name']: opt['kind'] for opt in PREPROCESS_OPTIONS}
    ordered = [m for m in methods if m != 'drop_empty_rows'] + ['drop_empty_rows']
    processed_dataset = dataset

    for method_name in ordered:
        kind = kinds.get(method_name, 'filter' if method_name == 'drop_empty_rows' else None)
        if kind == 'clean':
            processed_dataset = processed_dataset.map(
                lambda x, n=method_name: _apply_preprocessing_method(x, n, regex),
                desc=f"Applying {method_name}"
            )
        elif kind == 'filter':
            method = _METHODS.get(method_name)
            if method is not None:
                processed_dataset = method(processed_dataset)
        if progress_callback:
            progress_callback(f"Applied {method_name}")

    return processed_dataset


# Fields that may hold text across different dataset schemas
_TEXT_FIELDS = ('text', 'instruction', 'input', 'output', 'content', 'sentence')


def _apply_preprocessing_method(example: dict, method_name: str, regex: str = '') -> dict:
    """Apply a single text preprocessing method to all known text fields in example."""
    method = _METHODS.get(method_name)
    if method is None:
        return example
    for field in _TEXT_FIELDS:
        if field in example and isinstance(example[field], str):
            if method_name == 'remove_matches':
                example[field] = method(example[field], regex)
            else:
                example[field] = method(example[field])
    return example


def lowercase(text: str) -> str:
    """Convert text to lowercase"""
    return text.lower()


def remove_matches(text: str, pattern: str = '') -> str:
    """Delete every span matching `pattern`, never drop the row.

    re.MULTILINE always, non-negotiable: rows are packed multi-paragraph
    blobs, so without it `^` and `$` anchor to the whole row instead of
    each line, and something like `^\\d+$` (a subtitle-index line) matches
    nothing — silently, not an error.

    ponytail: no catastrophic-backtracking guard (`(a+)+$` on a huge
    folder hangs). Python's `re` has no timeout; buying one means a
    subprocess or a third-party engine for a self-inflicted hang the
    user can already Cancel. Upgrade path: a regex engine with a timeout
    if this ever bites someone for real.
    """
    if not pattern:
        return text
    return re.sub(pattern, '', text, flags=re.MULTILINE)


def strip_html(text: str) -> str:
    """Remove HTML/XML tags, then unescape entities the tags were
    hiding (&amp; -> &) so what's left is what a reader would see."""
    return html.unescape(re.sub(r'<[^>]+>', '', text))


def strip_control_chars(text: str) -> str:
    """Remove invisible non-printable characters, keeping the whitespace
    that actually structures text (\\n, \\t)."""
    return ''.join(ch for ch in text
                   if ch in '\n\t' or unicodedata.category(ch) != 'Cc')


def normalize_unicode(text: str) -> str:
    """NFC, not NFKC: NFC merges the same character written two ways
    (an accented letter as one codepoint vs. letter+combining accent)
    without also folding distinct-but-similar characters (fullwidth
    digits, ligatures) into each other, which NFKC would."""
    return unicodedata.normalize('NFC', text)


def tidy_whitespace(text: str) -> str:
    """Collapse spaces/tabs within a line, trim trailing whitespace on
    each line, and collapse 3+ blank lines to one. Never touches a
    single \\n — replaces normalize_whitespace, which collapsed ALL
    whitespace (including newlines) to one space and so erased the
    paragraph rows the dataset splitter built."""
    lines = [re.sub(r'[ \t]+', ' ', line).rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)
    # A run of 4+ consecutive '\n' is 3+ blank lines (each blank line
    # after the first adds exactly one '\n'); collapse it to 2 '\n' = 1
    # blank line. 1 or 2 blank lines (2 or 3 '\n') are left alone.
    return re.sub(r'\n{4,}', '\n\n', text)


def remove_urls(text: str) -> str:
    """Remove URLs from text"""
    return re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)


def remove_duplicates(dataset):
    """
    Remove duplicate entries from dataset

    Args:
        dataset: HuggingFace dataset

    Returns:
        Dataset with duplicates removed
    """
    dataset = ensure_text_column(dataset)
    seen = set()

    def filter_duplicates(example):
        text = example.get('text', '')
        if isinstance(text, str):
            text_hash = hash(text)
        else:
            text_hash = hash(str(text))

        if text_hash in seen:
            return False
        seen.add(text_hash)
        return True

    return dataset.filter(filter_duplicates)


def drop_empty_rows(dataset):
    """Forced, last, unconditional (spec §6.3): a blank row surviving to
    training is an all-padding row, the exact NaN-loss case _collate has
    to clamp around. Not a checkbox — the one setting that can quietly
    kill a run."""
    dataset = ensure_text_column(dataset)
    return dataset.filter(lambda ex: has_text(ex.get('text')))


def preview_preprocessing(text: str, methods: list, regex: str = '') -> dict:
    """
    Show before/after preview of preprocessing

    Args:
        text: Input text to preview
        methods: List of preprocessing methods to apply
        regex: The pattern for remove_matches, if requested

    Returns:
        {'before': '...', 'after': '...', 'changes': [...]}

    Only 'clean' methods are string->string. A 'filter' method
    (remove_duplicates) takes a whole DATASET, so calling it here raised
    AttributeError and killed the preview for every preset that includes
    it — which is the recommended one. Its effect is a row that isn't
    there; dataset_choice.filter_note reports that in words instead.
    """
    cleaners = {opt['name'] for opt in PREPROCESS_OPTIONS
                if opt['kind'] == 'clean'}
    before = text
    after = text
    changes = []

    for method_name in methods:
        if method_name not in cleaners:
            continue
        method = _METHODS.get(method_name)
        if method is not None:
            prev = after
            after = method(after, regex) if method_name == 'remove_matches' else method(after)
            if after != prev:
                changes.append(method_name)

    return {
        'before': before[:200],
        'after': after[:200],
        'changes': changes
    }


# The name -> function table the saved config's operation names dispatch through.
_METHODS = {
    'lowercase': lowercase,
    'remove_matches': remove_matches,
    'strip_html': strip_html,
    'strip_control_chars': strip_control_chars,
    'normalize_unicode': normalize_unicode,
    'tidy_whitespace': tidy_whitespace,
    'remove_urls': remove_urls,
    'remove_duplicates': remove_duplicates,
    'drop_empty_rows': drop_empty_rows,
}
