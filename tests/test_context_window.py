"""
Unit tests for backend.context_window (pure functions, no Qt).

Tokenizer fixture mirrors tests/test_instruct_masking.py's
_write_word_tokenizer: a real WordLevel tokenizer with whitespace splitting,
saved to the project layout load_tokenizer_from_project expects, so token
*counts* are real (unlike a no-pre_tokenizer tokenizer that collapses any
sentence to a single [UNK]).
"""
import json

import datasets as hfd
import pytest

from backend import context_window


def _write_word_tokenizer(project, vocab_size=300):
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok_dir = project / 'tokenizer'
    tok_dir.mkdir(parents=True, exist_ok=True)

    vocab = {'[UNK]': 0, '[PAD]': 1, '[BOS]': 2, '[EOS]': 3}
    for i in range(4, vocab_size):
        vocab[f'w{i}'] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()  # one token per word
    tok.save(str(tok_dir / 'tokenizer.json'))
    (tok_dir / 'metadata.json').write_text(json.dumps(
        {'source': 'custom', 'type': 'wordlevel', 'vocab_size': vocab_size}))


def _write_dataset(project, texts):
    (project / 'datasets').mkdir(exist_ok=True)
    hfd.Dataset.from_dict({'text': texts}).save_to_disk(
        str(project / 'datasets' / 'preprocessed_data'))


@pytest.fixture
def project(tmp_path):
    _write_word_tokenizer(tmp_path)
    return tmp_path


class TestMeasureMaxTokens:
    def test_max_tokens_equals_longest_row(self, project):
        # Real tokenizer, real word-level ids; from_pretrained wraps it with
        # a PreTrainedTokenizerFast that has no post-processor, so calling
        # with default add_special_tokens adds nothing extra here — the
        # measured length is exactly the whitespace-split word count.
        _write_dataset(project, [
            'w4 w5 w6',
            'w4 w5 w6 w7 w8',   # longest: 5 tokens
            'w4',
        ])
        result = context_window.measure_max_tokens(str(project))
        assert 'error' not in result
        assert result['max_tokens'] == 5
        assert result['total_rows'] == 3
        assert result['scanned'] == 3
        assert result['capped'] is False

    def test_off_by_one_arithmetic(self, project):
        from backend.tokenizer_manager import load_tokenizer_from_project

        text = 'w4 w5 w6 w7 w8 w9 w10'  # exactly M tokens
        _write_dataset(project, [text])
        result = context_window.measure_max_tokens(str(project))
        m = result['max_tokens']
        assert m == 7

        v = context_window.suggest_window(m)['value']

        # Simulate the real collate: EOS appended to the text before
        # tokenizing to max_length=v+1 (see defs_tail.py:106-117). This must
        # NOT truncate the row -- i.e. v+1 tokens must be enough to hold all
        # M original tokens plus the appended EOS.
        tokenizer = load_tokenizer_from_project(str(project))
        eos = tokenizer.eos_token
        enc = tokenizer([text + eos], truncation=True, max_length=v + 1)
        assert len(enc['input_ids'][0]) >= m + 1

    def test_cap_labels_scanned_and_total_rows_separately(self, project):
        _write_dataset(project, ['w4 w5', 'w4 w5 w6', 'w4', 'w5 w6 w7 w8'])
        result = context_window.measure_max_tokens(str(project), cap=2)
        assert 'error' not in result
        assert result['capped'] is True
        assert result['scanned'] == 2
        assert result['total_rows'] == 4

    def test_missing_tokenizer_returns_error_not_raise(self, tmp_path):
        _write_dataset(tmp_path, ['w4 w5'])
        result = context_window.measure_max_tokens(str(tmp_path))
        assert 'error' in result
        assert isinstance(result['error'], str)

    def test_missing_dataset_returns_error_not_raise(self, project):
        result = context_window.measure_max_tokens(str(project))
        assert 'error' in result
        assert isinstance(result['error'], str)


class TestSuggestWindow:
    def test_rounds_up_to_multiple_of_128(self):
        assert context_window.suggest_window(200) == {'value': 256, 'truncates': False}
        assert context_window.suggest_window(128) == {'value': 128, 'truncates': False}

    def test_floor_is_128_not_zero(self):
        assert context_window.suggest_window(1)['value'] == 128

    def test_ceiling_caps_at_max_context(self):
        assert context_window.suggest_window(5000, 1024) == {'value': 1024, 'truncates': True}

    def test_no_ceiling_when_under_max_context(self):
        assert context_window.suggest_window(200, 1024) == {'value': 256, 'truncates': False}
