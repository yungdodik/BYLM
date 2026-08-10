"""
Live HuggingFace dataset search for BYLM.

Sibling of backend/pretrained_manager.py's search_models/assess_model, for the
other half of the wizard: the user browses the Hub for something to train ON,
instead of picking from the small hand-written catalog in
DatasetManager.get_available_datasets.

Two levels, because they cost very different amounts of time:

  * search_datasets() — one Hub call, ~0.1s for 50 rows. Everything it knows
    comes from the repo's tags, which reliably carry "needs a login" and "what
    kind of data is in here" and nothing else.
  * inspect_dataset() — the authoritative answer for ONE dataset: real column
    names, row counts, download size AND a sample value per column, no data
    downloaded. It tries HuggingFace's datasets-server /info endpoint first
    (~0.2s, a plain HTTPS read — see _server_info), a second /first-rows GET
    for the sample values (see _first_rows/_sample_values — degrades to no
    samples on any failure, never blocks the step), and only falls back to
    load_dataset_builder — which resolves the repo's WHOLE data-file list and
    was measured taking 4s to 169s depending on the repo — when /info
    doesn't have an answer.

search_datasets() and the load_dataset_builder fallback go through
hf_mode.online(); a cache probe on another thread would otherwise flip
HuggingFace offline mid-call (see backend/hf_mode.py). _server_info()
deliberately does not: it is a public HTTPS read that never needs the offline
flag, and that independence is what stops one slow repo from queuing up every
other Hub call behind hf_mode's single lock.
"""

import re

from backend import hf_mode
# The "is this column writing" rule is owned by the preprocessing side (it is
# what ensure_text_column depends on); browsing just asks it the same question
# about a dataset nobody has downloaded yet.
from backend.dataset_preprocessor import is_text

# A dataset selection is either a plain repo id ("tatsu-lab/alpaca") or a repo
# id plus the version the user chose ("wikitext:wikitext-2-raw-v1"). A colon
# cannot appear in a HuggingFace repo id, so it is a safe separator.
_CONFIG_SEP = ':'


def split_dataset_id(selection: str) -> tuple:
    """'wikitext:wikitext-2-raw-v1' -> ('wikitext', 'wikitext-2-raw-v1').

    A selection with no version returns (id, None). This is the one place that
    encoding is defined; anything that loads a user-picked dataset should go
    through here rather than splitting the string itself.
    """
    selection = str(selection or '')
    if _CONFIG_SEP in selection:
        dataset_id, config = selection.split(_CONFIG_SEP, 1)
        return dataset_id, (config or None)
    return selection, None


def join_dataset_id(dataset_id: str, config=None) -> str:
    """Inverse of split_dataset_id."""
    return f"{dataset_id}{_CONFIG_SEP}{config}" if config else str(dataset_id)


# ------------------------------------------------------------------
# Live HuggingFace Hub search
# ------------------------------------------------------------------

def search_datasets(query: str = "", limit: int = 50) -> list[dict]:
    """
    Search the live HuggingFace Hub for text datasets this app could train on,
    most-downloaded first.

    Each result dict tells the UI whether the dataset is worth offering
    (`supported`) and, if not, a one-sentence plain-language reason. That
    verdict comes from the repo's tags only — cheap, and right about logins and
    data kinds. The full check (real columns, real size, old file formats) is
    inspect_dataset, run when the user actually picks one.

    Raises:
        RuntimeError: if the search fails (e.g. no internet).
    """
    try:
        from huggingface_hub import HfApi
    except Exception as e:
        raise RuntimeError(
            f"Can't search HuggingFace: the huggingface_hub package is missing "
            f"or broken ({e}). Reinstall the app's Python dependencies and try again."
        ) from e

    try:
        with hf_mode.online():
            results = list(HfApi().list_datasets(
                search=query,
                # The Hub's own "there is writing in this one" tag, narrowed to
                # repos meant for generating text. modality:text alone still
                # puts tokenized blobs, eval sets and even speech data at the
                # top by downloads (measured against the live Hub).
                filter=["modality:text", "task_categories:text-generation"],
                sort="downloads",
                direction=-1,
                limit=limit,
                expand=['downloads', 'likes', 'gated', 'tags', 'description'],
            ))
    except Exception as e:
        raise RuntimeError(
            f"Couldn't search HuggingFace for datasets.\n\n"
            f"{type(e).__name__}: {e}\n\n"
            "If that mentions the network, check your internet connection and try again."
        ) from e

    rows = []
    for r in results:
        tags = list(getattr(r, 'tags', None) or [])
        supported, reason = assess_tags(tags, bool(getattr(r, 'gated', False)))
        downloads = getattr(r, 'downloads', 0) or 0
        rows.append({
            'id': r.id,
            'name': r.id,
            'description': f"{_rows_hint(tags)} · {downloads:,} downloads"
                           + (f" — {_summary(getattr(r, 'description', ''))}"
                              if _summary(getattr(r, 'description', '')) else ""),
            'downloads': downloads,
            'likes': getattr(r, 'likes', 0) or 0,
            'supported': supported,
            'reason': reason,
        })
    return rows


# Tags that mean the rows are pictures/sound/video rather than writing. A repo
# can carry several (an image-captioning set is image AND text); those are fine,
# the text column is still there, so this only bites when NO text tag is present.
_TEXT_TAGS = {'modality:text', 'format:text'}


def assess_tags(tags, gated) -> tuple:
    """Verdict from a search row's tags alone — no extra network call.

    Only says no to the two things tags are reliable about. Everything else is
    left to inspect_dataset, which looks at the dataset itself.

    Returns (True, "") or (False, one-sentence-reason).
    """
    if gated:
        return False, ("This dataset needs a HuggingFace account and the owner's "
                       "permission before it can be downloaded.")
    tags = {str(t).lower() for t in (tags or [])}
    if not (tags & _TEXT_TAGS):
        return False, ("This dataset doesn't hold any writing, so there is nothing "
                       "in it for a language model to learn from.")
    return True, ""


def _summary(description) -> str:
    """First readable line of the Hub description. The UI elides it, so this
    doesn't need to truncate — cutting it here just clipped it regardless of
    how much room the window actually had."""
    text = re.sub(r'\s+', ' ', str(description or '')).strip()
    # Every dataset card opens with the same boilerplate heading.
    text = re.sub(r'^Dataset Card for ?"?[^"]*"? ?', '', text)
    text = re.sub(r'^Dataset Summary ?', '', text).strip()
    return text


def _rows_hint(tags) -> str:
    """'about 1M to 10M rows' from the Hub's size_categories tag, or ''."""
    for tag in (tags or []):
        tag = str(tag)
        if tag.startswith('size_categories:'):
            band = tag.split(':', 1)[1]
            band = band.replace('n<1K', 'under 1 thousand rows')
            if 'rows' in band:
                return band
            low, _, high = band.partition('<n<')
            if low and high:
                return f"{low} to {high} rows"
            if band.startswith('n>'):
                return f"over {band[2:]} rows"
            return band
    return "size unknown"


def _size_label(num_bytes) -> str:
    """'1.8 GB' — how much has to come down the wire before training starts."""
    if not num_bytes:
        return "size unknown"
    if num_bytes < 1024:
        return "under 1 KB"
    mb = num_bytes / 1024 ** 2
    if mb >= 1024 ** 2:      # fineweb is 87 PB — "87755.2 GB" reads as a typo
        return f"{mb / 1024 ** 2:.1f} TB"
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.0f} MB" if mb >= 1 else f"{num_bytes / 1024:.0f} KB"


# Downloads bigger than this get a warning before Next is pressed. Not a
# refusal — a big dataset works, it just ties up the machine for a long time.
_BIG_DOWNLOAD_BYTES = 1024 ** 3
# Below this many rows there is too little material to teach a model much. Also
# a warning, not a refusal: a small dataset is the right choice for a first try.
_FEW_ROWS = 1000


def _server_info(dataset_id: str):
    """The fast path: ONE plain HTTPS GET to HuggingFace's datasets-server
    /info endpoint, which answers in ~0.2s what load_dataset_builder takes
    4-169s to resolve for the same repo (measured).

    Deliberately stdlib-only (urllib, no huggingface_hub) and deliberately
    outside hf_mode's lock: this is a public read that never needs the
    offline flag, and NOT taking that lock is the actual fix — it's what
    keeps a slow or hung repo from queuing every other Hub call in the app
    behind it (see backend/hf_mode.py's docstring for that bug). It is also
    the ONLY thing on the fast path that touches the network, so it's the one
    seam the tests monkeypatch.

    Returns the parsed JSON, or None on ANY failure — timeout, 404, bad JSON,
    or the server itself reporting the conversion failed — so callers always
    have a clean, cheap way to fall back to the builder path.
    """
    import json
    import urllib.request
    from urllib.parse import quote

    url = "https://datasets-server.huggingface.co/info?dataset=" + quote(dataset_id, safe='')
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read())
    except Exception:
        return None
    if not isinstance(data, dict) or data.get('failed') or not data.get('dataset_info'):
        return None
    return data


def _first_rows(dataset_id: str, config: str, split: str):
    """The sample-values sibling of _server_info: ONE plain HTTPS GET to
    datasets-server's /first-rows endpoint, same stdlib-urllib shape, same
    blanket except -> None on ANY failure (404, gated repo, timeout, bad
    JSON). Callers must degrade quietly on None — the column picker still
    works with names only, the step is never blocked by a missing sample.
    """
    import json
    import urllib.request
    from urllib.parse import quote

    url = ("https://datasets-server.huggingface.co/first-rows"
           f"?dataset={quote(dataset_id, safe='')}"
           f"&config={quote(config, safe='')}"
           f"&split={quote(split, safe='')}")
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read())
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get('rows'):
        return None
    return data


def _sample_values(dataset_id: str, config: str, split: str, columns: list) -> dict:
    """{column_name: first-row value, clipped} for the column-choice picker
    (spec §4.2: each row shows its column's first non-empty value). Never
    raises — a missing or unusable sample just means an empty dict, and the
    picker falls back to names-only (spec §4.5)."""
    try:
        data = _first_rows(dataset_id, config, split)
        row = (data or {}).get('rows', [{}])[0].get('row', {})
    except Exception:
        return {}
    if not isinstance(row, dict):
        return {}
    out = {}
    for c in columns:
        v = row.get(c)
        if v is not None:
            out[c] = str(v)[:200]
    return out


def _finish(out, no_text_reason, partial=False) -> dict:
    """Shared tail for both the fast (server) and fallback (builder) paths:
    decide supported/warning from columns/text_columns/rows/bytes already set
    on `out`. `partial` (server path only, HF converted just part of the
    repo) means `rows` is a floor, so the "too few rows" warning would be
    misleading; the "too big" warning is safe either way since a floor still
    proves the download is at least that big.
    """
    if not out['columns']:
        out['reason'] = ("This dataset doesn't say what is inside it, so the app "
                         "can't tell whether it holds any writing.")
        return out
    if not out['text_columns']:
        out['reason'] = no_text_reason
        return out

    out['supported'] = True
    if out['bytes'] >= _BIG_DOWNLOAD_BYTES:
        out['warning'] = (f"This is a big one — about {out['size_label']} has to be "
                          "downloaded, which can take a long time and a lot of disk space.")
    elif out['rows'] and out['rows'] < _FEW_ROWS and not partial:
        out['warning'] = (f"Only {out['rows']:,} row{'' if out['rows'] == 1 else 's'} of "
                          "writing. HuggingFace counts what it can read as a table, so a "
                          "repo of files it can't open looks tiny here. That is very "
                          "little to learn from — expect rough results.")
    return out


def _from_server_info(out, data, config):
    """Fill `out` from datasets-server's /info JSON. Returns the finished
    dict, or None if `config` was explicitly requested but isn't one of the
    configs the server knows about — the caller then falls through to the
    builder path instead of reporting a false "not found"."""
    dataset_info = data.get('dataset_info') or {}
    configs = list(dataset_info)
    if config:
        if config not in dataset_info:
            return None
        chosen = config
    elif len(configs) == 1:
        chosen = configs[0]
    elif 'default' in dataset_info:
        # A collection that names one version 'default' does not need the user
        # to pick: load_dataset takes that one too, which is what the builder
        # path has always done. The alternatives still go in `configs` so the
        # version dropdown offers them (fineweb ships 114 — demanding a choice
        # there would be a step backwards).
        chosen = 'default'
        out['configs'] = configs
    else:
        out['configs'] = configs
        out['reason'] = ("This collection comes in several versions and one has to be "
                         "chosen before it can be used.")
        return out

    entry = dataset_info[chosen] or {}
    features = entry.get('features') or {}
    out['columns'] = list(features)
    out['text_columns'] = [name for name, f in features.items() if is_text(f)]
    splits = entry.get('splits') or {}
    out['rows'] = sum((s.get('num_examples') or 0) for s in splits.values())
    out['bytes'] = int(entry.get('dataset_size') or 0)
    out['size_label'] = _size_label(out['bytes'])
    if out['columns'] and splits:
        # /first-rows needs one real split name; any one will do for a
        # sample. Failure here (gated repo, timeout, 404) degrades to {} —
        # the picker still works with column names alone (spec §4.5).
        out['sample_values'] = _sample_values(
            out['id'], chosen, next(iter(splits)), out['columns'])
    return _finish(out, _no_text_reason(_server_kinds(features)),
                   partial=bool(data.get('partial')))


def _builder(dataset_id: str, config=None):
    """The one metadata call. Downloads no data — just the dataset's
    description: column names, split sizes, total bytes."""
    from datasets import load_dataset_builder

    with hf_mode.online():
        return load_dataset_builder(dataset_id, config)


def _config_names(dataset_id: str) -> list:
    """The versions a collection ships, e.g. wikitext-2 vs wikitext-103."""
    from datasets import get_dataset_config_names

    try:
        with hf_mode.online():
            return list(get_dataset_config_names(dataset_id))
    except Exception:
        return []


# Every reason below was reproduced against the live Hub before being written
# here (see docs note in the pull request): a gated repo, a dataset that still
# ships an old loading script, a picture dataset, a spreadsheet dataset, and a
# collection that refuses to load without a version.
def _translate(error) -> tuple:
    """Turn one load_dataset_builder failure into (reason, needs_a_version)."""
    message = str(error)
    if 'gated' in message.lower():
        return ("This dataset needs a HuggingFace account and the owner's "
                "permission before it can be downloaded."), False
    if 'scripts are no longer supported' in message:
        return ("This dataset is published in an old style that the app can no "
                "longer open. Look for a newer copy of the same material."), False
    if 'Config name is missing' in message:
        return ("This collection comes in several versions and one has to be "
                "chosen before it can be used."), True
    if "doesn't exist on the Hub" in message or 'cannot be accessed' in message:
        return ("This dataset can't be found on HuggingFace any more — check the "
                "name, or pick another one."), False
    return ("This dataset can't be opened by the app. Pick another one."), False


def inspect_dataset(dataset_id: str, config=None) -> dict:
    """
    Everything the wizard needs about ONE dataset, without downloading it:
    which columns it has, how many rows, how big the download is, and whether
    this app can train on it at all.

    `dataset_id` may carry the chosen version ("wikitext:wikitext-2-raw-v1");
    an explicit `config` wins over one embedded in the id.

    Tries HuggingFace's datasets-server /info endpoint first (_server_info,
    ~0.2s, no lock). Only when that's unavailable, or doesn't know the
    requested config, does this fall back to today's load_dataset_builder
    path — which resolves the repo's whole data-file list and can take
    minutes on a big repo, so it's a last resort, not the default.

    Never raises — a dataset that cannot be opened comes back as
    supported=False with a plain-language `reason`, because this runs while the
    user is browsing and a browse must not blow up a wizard step.
    """
    dataset_id, embedded = split_dataset_id(dataset_id)
    config = config or embedded

    out = {
        'id': dataset_id,
        'config': config or '',
        'configs': [],
        'columns': [],
        'text_columns': [],
        'sample_values': {},   # column -> first-row value; {} when /first-rows degrades
        'rows': 0,
        'bytes': 0,
        'size_label': 'size unknown',
        'supported': False,
        'reason': '',
        'warning': '',
        'detail': '',          # raw error text, for a developer reading a log
    }

    server_data = _server_info(dataset_id)
    if server_data is not None:
        # The JSON comes off a live server, so an unexpected shape is a
        # question of when, not if. Any surprise drops to the builder path
        # rather than up to the caller — this function may not raise.
        try:
            result = _from_server_info(dict(out), server_data, config)
        except Exception:
            result = None
        if result is not None:
            return result
        # Named config wasn't in the server's response -> fall through below.

    try:
        builder = _builder(dataset_id, config)
    except Exception as e:
        reason, needs_version = _translate(e)
        out['reason'] = reason
        out['detail'] = f"{type(e).__name__}: {e}"
        if needs_version:
            out['configs'] = _config_names(dataset_id)
        return out

    info = builder.info
    features = dict(info.features or {})
    out['columns'] = list(features)
    out['text_columns'] = [name for name, f in features.items() if is_text(f)]
    splits = info.splits or {}
    out['rows'] = sum(getattr(s, 'num_examples', 0) or 0 for s in splits.values())
    out['bytes'] = int(info.dataset_size or 0)
    out['size_label'] = _size_label(out['bytes'])
    return _finish(out, _no_text_reason(_feature_kinds(features)))


_PICTURE_OR_SOUND = ('image', 'audio', 'video')


def _no_text_reason(kinds: str) -> str:
    """Why this dataset has nothing to train on, given a blob of its column
    KINDS. One copy of the two sentences: the server path and the builder path
    describe a column's kind differently (a "_type" string vs a Feature class
    name), but that difference is one join, not two functions."""
    if any(k in kinds for k in _PICTURE_OR_SOUND):
        return ("This dataset holds pictures or sound rather than writing, so "
                "there is nothing in it to train a language model on.")
    return ("This dataset has no column of writing in it — only numbers or "
            "labels — so there is nothing for the model to read.")


def _server_kinds(features) -> str:
    """datasets-server rows carry "_type": "Image"/"Audio"/... in the JSON."""
    return ' '.join(str(f.get('_type', '')).lower()
                    for f in features.values() if isinstance(f, dict))


def _feature_kinds(features) -> str:
    """The builder path has real Feature objects instead."""
    return ' '.join(type(f).__name__.lower() for f in features.values())


def assess_dataset(dataset_id: str, config=None) -> tuple:
    """
    Decide whether BYLM can train on this dataset, downloading none of it.

    Checked in order: the dataset opens at all (no HuggingFace login needed, not
    published in the old script style, still exists, no missing version choice),
    it says what is inside it, and at least one of its columns is writing.

    Returns (True, "") if the dataset is fine to use, else
    (False, one-sentence-reason).
    """
    result = inspect_dataset(dataset_id, config)
    return result['supported'], result['reason']
