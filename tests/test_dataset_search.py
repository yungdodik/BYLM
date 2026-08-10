"""The dataset browser must refuse what it can't train on — in plain English.

Every rejection class below was reproduced against the live Hub before being
written here (gated repo, old loading-script repo, picture dataset, spreadsheet
dataset, collection with no version chosen, deleted repo). These tests replay
them from fakes so the suite never touches the network.

Same shape as tests/test_unsupported_architectures.py, including its rule: the
user is not a software engineer, so a reason may not read like a stack trace.

Run:  py -3.13 -m pytest tests/test_dataset_search.py -q
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import dataset_search  # noqa: E402
from backend.dataset_search import (  # noqa: E402
    assess_dataset, assess_tags, inspect_dataset, join_dataset_id,
    split_dataset_id,
)


# ---- fakes shaped like the datasets library's own objects -----------------
class Value:
    def __init__(self, dtype):
        self.dtype = dtype


class Image:
    dtype = None


class ClassLabel:
    dtype = 'int64'


class _Split:
    def __init__(self, n):
        self.num_examples = n


class _Info:
    def __init__(self, features, rows, size):
        self.features = features
        self.splits = {'train': _Split(rows)}
        self.dataset_size = size


class _Builder:
    def __init__(self, features, rows=50_000, size=13_000_000):
        self.info = _Info(features, rows, size)


def fake_hub(monkeypatch, builder=None, error=None, configs=(), server_info=None):
    """Replace the network calls in backend.dataset_search. server_info
    defaults to None so these tests exercise the load_dataset_builder
    fallback path, same as before _server_info existed."""
    def _builder(dataset_id, config=None):
        if error is not None:
            raise error
        return builder
    monkeypatch.setattr(dataset_search, '_builder', _builder)
    monkeypatch.setattr(dataset_search, '_config_names', lambda _id: list(configs))
    monkeypatch.setattr(dataset_search, '_server_info', lambda _id: server_info)


TEXT_ONLY = {'text': Value('string')}


def plain_english(reason):
    """No class names, no tracebacks, no code fragments."""
    return bool(reason) and not any(c in reason for c in '_()[]')


# ---- the happy path -------------------------------------------------------
def test_a_normal_text_dataset_is_accepted(monkeypatch):
    fake_hub(monkeypatch, _Builder(TEXT_ONLY))
    ok, reason = assess_dataset('roneneldan/TinyStories')
    assert ok, f'a plain text dataset was refused: {reason}'
    assert reason == ''


def test_columns_and_size_come_back_for_the_card(monkeypatch):
    fake_hub(monkeypatch, _Builder(
        {'instruction': Value('string'), 'label': ClassLabel()},
        rows=52_002, size=44_095_043))
    d = inspect_dataset('tatsu-lab/alpaca')
    assert d['supported']
    assert d['text_columns'] == ['instruction']
    assert d['rows'] == 52_002
    assert d['size_label'] == '42 MB'


# ---- one case per verified rejection class --------------------------------
REJECTIONS = {
    'gated': dict(error=RuntimeError(
        "Dataset 'meta-llama/Llama-3.1-8B-evals' is a gated dataset on the Hub. "
        "You must be authenticated to access it.")),
    'loading script': dict(error=RuntimeError(
        'Dataset scripts are no longer supported, but found tiny_shakespeare.py')),
    'no version chosen': dict(error=ValueError(
        "Config name is missing.\nPlease pick one among the available configs: "
        "['wikitext-2-raw-v1']"), configs=('wikitext-2-raw-v1',)),
    'deleted': dict(error=RuntimeError(
        "Dataset 'no/such' doesn't exist on the Hub or cannot be accessed.")),
    'pictures': dict(builder=_Builder({'image': Image(), 'label': ClassLabel()})),
    'no writing at all': dict(builder=_Builder({'sepal_width': Value('float64')})),
    'nothing described': dict(builder=_Builder({})),
}


@pytest.mark.parametrize('case', sorted(REJECTIONS))
def test_each_failure_class_is_refused_in_plain_english(monkeypatch, case):
    fake_hub(monkeypatch, **REJECTIONS[case])
    ok, reason = assess_dataset('some/dataset')
    assert not ok, f'{case} should not be offered as trainable'
    assert plain_english(reason), f'{case} reason reads like a stack trace: {reason!r}'


def test_a_collection_offers_its_versions_instead_of_dead_ending(monkeypatch):
    """WikiText refuses to load until a version is picked, so the step has to
    be able to show the list."""
    fake_hub(monkeypatch, **REJECTIONS['no version chosen'])
    d = inspect_dataset('wikitext')
    assert not d['supported']
    assert d['configs'] == ['wikitext-2-raw-v1']


def test_browsing_never_raises(monkeypatch):
    """A browse must not blow up the wizard step, whatever the Hub does."""
    fake_hub(monkeypatch, error=OSError('WinError 10054: connection reset by peer'))
    ok, reason = assess_dataset('some/dataset')
    assert not ok and plain_english(reason)


# ---- size is a warning, never a refusal -----------------------------------
def test_a_huge_dataset_is_allowed_but_warned_about(monkeypatch):
    fake_hub(monkeypatch, _Builder(TEXT_ONLY, rows=2_119_719, size=1_930_726_793))
    d = inspect_dataset('roneneldan/TinyStories')
    assert d['supported'], 'size must never refuse a dataset'
    assert '1.8 GB' in d['warning']


def test_a_tiny_dataset_is_allowed_but_warned_about(monkeypatch):
    fake_hub(monkeypatch, _Builder(TEXT_ONLY, rows=150, size=8_600))
    d = inspect_dataset('scikit-learn/iris')
    assert d['supported']
    assert d['warning'] and plain_english(d['warning'])


# ---- the fast path: datasets-server /info JSON, trimmed real responses ----
HUMANEVAL_INFO = {
    "dataset_info": {
        "default": {
            "features": {
                "task_id": {"dtype": "string", "_type": "Value"},
                "prompt": {"dtype": "string", "_type": "Value"},
            },
            "splits": {"test": {"name": "test", "num_bytes": 194394, "num_examples": 164}},
            "dataset_size": 194394,
            "config_name": "default",
        }
    },
    "pending": [], "failed": [], "partial": False,
}

MMLU_INFO = {
    "dataset_info": {
        "anatomy": {
            "features": {"question": {"dtype": "string", "_type": "Value"}},
            "splits": {"test": {"name": "test", "num_bytes": 1000, "num_examples": 135}},
            "dataset_size": 1000,
        },
        "astronomy": {
            "features": {"question": {"dtype": "string", "_type": "Value"}},
            "splits": {"test": {"name": "test", "num_bytes": 2000, "num_examples": 152}},
            "dataset_size": 2000,
        },
    },
    "pending": [], "failed": [], "partial": False,
}


def test_server_info_fast_path_fills_the_card(monkeypatch):
    fake_hub(monkeypatch, server_info=HUMANEVAL_INFO)
    d = inspect_dataset('openai/openai_humaneval')
    assert d['supported']
    assert d['columns'] == ['task_id', 'prompt']
    assert d['text_columns'] == ['task_id', 'prompt']
    assert d['rows'] == 164
    assert d['size_label'] == '190 KB'


def test_server_info_many_configs_asks_for_a_version(monkeypatch):
    fake_hub(monkeypatch, server_info=MMLU_INFO)
    d = inspect_dataset('cais/mmlu')
    assert not d['supported']
    assert d['configs'] == ['anatomy', 'astronomy']
    assert 'several versions' in d['reason']


def test_server_info_many_configs_with_one_chosen_is_supported(monkeypatch):
    fake_hub(monkeypatch, server_info=MMLU_INFO)
    d = inspect_dataset('cais/mmlu', config='astronomy')
    assert d['supported']
    assert d['rows'] == 152


def test_a_version_named_default_is_not_asked_about(monkeypatch):
    """fineweb ships 114 versions, one of them called 'default' — which is the
    one load_dataset takes on its own. Making the user pick from 114 would be a
    step backwards from the builder path, so 'default' is used and the rest are
    still offered in the dropdown."""
    info = {
        "dataset_info": {
            "default": {
                "features": {"text": {"dtype": "string", "_type": "Value"}},
                "splits": {"train": {"name": "train", "num_bytes": 900, "num_examples": 9000}},
                "dataset_size": 900,
            },
            "CC-MAIN-2013-20": {
                "features": {"text": {"dtype": "string", "_type": "Value"}},
                "splits": {"train": {"name": "train", "num_bytes": 5, "num_examples": 5}},
                "dataset_size": 5,
            },
        },
        "pending": [], "failed": [], "partial": False,
    }
    fake_hub(monkeypatch, server_info=info)
    d = inspect_dataset('HuggingFaceFW/fineweb')
    assert d['supported']
    assert d['rows'] == 9000                       # the 'default' version
    assert 'CC-MAIN-2013-20' in d['configs']       # the others stay on offer


def test_a_nested_column_does_not_blow_up_the_check(monkeypatch):
    """A chat-log column arrives as a LIST, not a dict — real, hit on
    ryanmarten/OpenThoughts-1k-sample. inspect_dataset may never raise while
    the user is browsing, and a nested column is not a column of writing."""
    info = {
        "dataset_info": {
            "default": {
                "features": {
                    "conversations": [{"from": {"dtype": "string", "_type": "Value"}}],
                    "text": {"dtype": "string", "_type": "Value"},
                },
                "splits": {"train": {"name": "train", "num_bytes": 10, "num_examples": 1000}},
                "dataset_size": 10,
            }
        },
        "pending": [], "failed": [], "partial": False,
    }
    fake_hub(monkeypatch, server_info=info)
    d = inspect_dataset('ryanmarten/OpenThoughts-1k-sample')
    assert d['supported']
    assert d['text_columns'] == ['text']            # the nested one is not text


def test_server_info_partial_suppresses_the_few_rows_warning(monkeypatch):
    partial_info = {
        "dataset_info": {
            "default": {
                "features": {"text": {"dtype": "string", "_type": "Value"}},
                "splits": {"train": {"name": "train", "num_bytes": 100, "num_examples": 5}},
                "dataset_size": 100,
            }
        },
        "pending": [], "failed": [], "partial": True,
    }
    fake_hub(monkeypatch, server_info=partial_info)
    d = inspect_dataset('m-a-p/FineFineWeb')
    assert d['supported']
    assert 'very little to learn' not in d['warning']


def test_server_info_none_falls_through_to_the_builder(monkeypatch):
    """Proves the fallback is wired, not merely written: _server_info fails
    and load_dataset_builder still answers today's way."""
    fake_hub(monkeypatch, _Builder(TEXT_ONLY), server_info=None)
    d = inspect_dataset('roneneldan/TinyStories')
    assert d['supported']
    assert d['text_columns'] == ['text']


# ---- the sample-values fast path: /first-rows, degrading quietly ---------
def test_first_rows_fills_sample_values(monkeypatch):
    fake_hub(monkeypatch, server_info=HUMANEVAL_INFO)
    monkeypatch.setattr(
        dataset_search, '_first_rows',
        lambda dataset_id, config, split: {
            'rows': [{'row': {'task_id': 'HumanEval/0', 'prompt': 'def foo():'}}]})
    d = inspect_dataset('openai/openai_humaneval')
    assert d['supported']
    assert d['sample_values'] == {'task_id': 'HumanEval/0', 'prompt': 'def foo():'}


@pytest.mark.parametrize('first_rows_result', [None, {}, {'rows': []}])
def test_first_rows_degrades_quietly(monkeypatch, first_rows_result):
    """404, gated repo, timeout — all collapse to None/empty from _first_rows.
    The control must still be fully usable: supported stays True, columns
    stay populated, only sample_values is empty."""
    fake_hub(monkeypatch, server_info=HUMANEVAL_INFO)
    monkeypatch.setattr(
        dataset_search, '_first_rows',
        lambda dataset_id, config, split: first_rows_result)
    d = inspect_dataset('openai/openai_humaneval')
    assert d['supported']
    assert d['columns'] == ['task_id', 'prompt']
    assert d['sample_values'] == {}


def test_first_rows_network_error_never_raises(monkeypatch):
    fake_hub(monkeypatch, server_info=HUMANEVAL_INFO)

    def _raise(dataset_id, config, split):
        raise TimeoutError('timed out')
    monkeypatch.setattr(dataset_search, '_first_rows', _raise)
    d = inspect_dataset('openai/openai_humaneval')
    assert d['supported']
    assert d['sample_values'] == {}


def test_size_label_under_1kb():
    assert dataset_search._size_label(29) == "under 1 KB"


# ---- the cheap, tags-only verdict used while listing search results -------
def test_tags_refuse_a_login_and_a_dataset_with_no_writing():
    ok, reason = assess_tags(['modality:text'], gated=True)
    assert not ok and plain_english(reason)

    ok, reason = assess_tags(['modality:image', 'modality:audio'], gated=False)
    assert not ok and plain_english(reason)

    ok, reason = assess_tags(['modality:image', 'modality:text'], gated=False)
    assert ok, 'a dataset with pictures AND writing still has writing in it'


# ---- the id + version encoding the wizard stores --------------------------
@pytest.mark.parametrize('dataset_id,config', [
    ('wikitext', 'wikitext-2-raw-v1'),
    ('tatsu-lab/alpaca', None),
])
def test_selection_string_round_trips(dataset_id, config):
    assert split_dataset_id(join_dataset_id(dataset_id, config)) == (dataset_id, config)


def test_a_version_in_the_id_reaches_the_hub_call(monkeypatch):
    seen = {}

    def _builder(dataset_id, config=None):
        seen.update(id=dataset_id, config=config)
        return _Builder(TEXT_ONLY)
    monkeypatch.setattr(dataset_search, '_builder', _builder)

    inspect_dataset('wikitext:wikitext-2-raw-v1')
    assert seen == {'id': 'wikitext', 'config': 'wikitext-2-raw-v1'}


# ---------------------------------------------------------------------------
# DatasetSearchVM — the two things that aren't shared with the model browser:
# reading rows must never start a search, and a click must fill `details`.
# ---------------------------------------------------------------------------
import os  # noqa: E402
import time  # noqa: E402

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('QT_QUICK_CONTROLS_STYLE', 'Basic')

from PyQt6.QtGui import QGuiApplication  # noqa: E402
from PyQt6.QtCore import QCoreApplication  # noqa: E402

from ui.bridge.dataset_search_vm import DatasetSearchVM  # noqa: E402


@pytest.fixture(scope='session')
def app():
    inst = QCoreApplication.instance() or QGuiApplication.instance()
    if inst is None:
        inst = QGuiApplication(sys.argv[:1])
    return inst


def _settle(app, predicate, timeout=10):
    t0 = time.time()
    while not predicate() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def test_reading_rows_never_starts_a_search(app, monkeypatch):
    hits = []

    def fake_search(query='', limit=50):
        hits.append(query)
        return [{'id': 'org/set', 'name': 'org/set', 'description': '',
                 'downloads': 1, 'likes': 0, 'supported': True, 'reason': ''}]
    monkeypatch.setattr(dataset_search, 'search_datasets', fake_search)

    vm = DatasetSearchVM()
    vm.searchDatasets('stories', False)
    _settle(app, lambda: not vm.busy)
    for _ in range(5):
        rows = vm.datasetRows(False)
    assert len(hits) == 1, 'datasetRows must not hit the network'
    assert [r['id'] for r in rows] == ['org/set']


def test_clicking_a_dataset_fills_the_details_strip(app, monkeypatch):
    fake_hub(monkeypatch, _Builder(TEXT_ONLY))

    vm = DatasetSearchVM()
    vm.inspect('org/set', '')
    assert vm.details['checking'] is True, 'the step must be able to say it is busy'
    _settle(app, lambda: not vm.details.get('checking'))

    assert vm.details['supported'] is True
    assert vm.details['text_columns'] == ['text']
    assert vm.selectionFor('wikitext', 'wikitext-2-raw-v1') == 'wikitext:wikitext-2-raw-v1'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
