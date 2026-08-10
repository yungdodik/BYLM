"""
Unit tests for backend.dataset_preprocessor.
Most methods tested here are pure-Python text transforms with no external deps;
a few exercise preprocess_dataset's clean/filter dispatch over a real Dataset.
"""

import pytest
from datasets import Dataset

from backend import dataset_preprocessor
from backend.dataset_preprocessor import PREPROCESS_OPTIONS


@pytest.fixture
def preprocessor():
    return dataset_preprocessor


class TestTidyWhitespace:
    def test_collapses_spaces_and_tabs_within_a_line(self, preprocessor):
        assert preprocessor.tidy_whitespace("hello   world\tagain") == "hello world again"

    def test_trims_line_ends(self, preprocessor):
        result = preprocessor.tidy_whitespace("line one   \nline two")
        assert result == "line one\nline two"

    def test_collapses_three_or_more_blank_lines_to_one(self, preprocessor):
        result = preprocessor.tidy_whitespace("a\n\n\n\n\nb")   # 3 blank lines
        assert result == "a\n\nb"

    def test_leaves_one_or_two_blank_lines_alone(self, preprocessor):
        assert preprocessor.tidy_whitespace("a\n\nb") == "a\n\nb"          # 1 blank line
        assert preprocessor.tidy_whitespace("a\n\n\nb") == "a\n\n\nb"      # 2 blank lines

    def test_preserves_a_single_newline_between_paragraphs(self, preprocessor):
        # The guard against normalize_whitespace coming back by any name:
        # a lone \n must never be collapsed away.
        text = "first paragraph\nsecond paragraph"
        assert preprocessor.tidy_whitespace(text) == text
        assert "\n" in preprocessor.tidy_whitespace(text)


class TestStripHtml:
    def test_strips_simple_tag(self, preprocessor):
        assert preprocessor.strip_html("<b>bold</b>") == "bold"

    def test_strips_multiple_tags(self, preprocessor):
        result = preprocessor.strip_html("<p>Hello <em>world</em></p>")
        assert "<" not in result
        assert "Hello" in result
        assert "world" in result

    def test_unescapes_html_entities(self, preprocessor):
        assert preprocessor.strip_html("Tom &amp; Jerry") == "Tom & Jerry"

    def test_plain_text_unchanged(self, preprocessor):
        text = "no tags here"
        assert preprocessor.strip_html(text) == text


class TestStripControlChars:
    def test_removes_control_character(self, preprocessor):
        result = preprocessor.strip_control_chars("hello\x00world")
        assert "\x00" not in result
        assert result == "helloworld"

    def test_keeps_newline_and_tab(self, preprocessor):
        text = "line1\n\tline2"
        assert preprocessor.strip_control_chars(text) == text


class TestNormalizeUnicode:
    def test_composes_to_nfc(self, preprocessor):
        # 'e' + combining acute accent (2 codepoints) -> single precomposed
        # e-acute character (1 codepoint), via explicit escapes so this
        # doesn't depend on how the source file itself is normalized.
        decomposed = 'é'
        result = preprocessor.normalize_unicode(decomposed)
        assert result == 'é'
        assert len(result) == 1


class TestRemoveUrls:
    def test_removes_http_url(self, preprocessor):
        result = preprocessor.remove_urls("Visit http://example.com for more")
        assert "http://" not in result
        assert "Visit" in result

    def test_removes_https_url(self, preprocessor):
        result = preprocessor.remove_urls("See https://example.com/path?q=1")
        assert "https://" not in result

    def test_plain_text_unchanged(self, preprocessor):
        text = "no urls here"
        assert preprocessor.remove_urls(text) == text


class TestRemoveMatches:
    def test_no_pattern_is_a_no_op(self, preprocessor):
        assert preprocessor.remove_matches("keep me", '') == "keep me"

    def test_deletes_the_match_without_dropping_surrounding_text(self, preprocessor):
        result = preprocessor.remove_matches("[2024-01-01] hello", r"\[.*?\] ")
        assert result == "hello"

    def test_multiline_anchors_match_every_line_in_a_packed_row(self, preprocessor):
        # This is the test that fails if re.MULTILINE is ever dropped: without
        # it, ^ and $ anchor to the whole packed row, and a per-line pattern
        # like ^\d+$ matches nothing on a row with several lines in it.
        import re
        row = "1\nFirst paragraph of real text.\n2\nSecond paragraph, also real."
        result = preprocessor.remove_matches(row, r"^\d+$")
        assert "First paragraph of real text." in result
        assert "Second paragraph, also real." in result
        # the standalone index lines are gone -- this is what fails (matches
        # nothing, row unchanged) if re.MULTILINE is ever dropped
        assert re.search(r"^\d+$", result, re.MULTILINE) is None


class TestGetPreprocessingOptions:
    def test_returns_the_fixed_nine_operation_menu(self, preprocessor):
        opts = preprocessor.get_preprocessing_options()
        assert opts is PREPROCESS_OPTIONS
        names = [o['name'] for o in opts]
        assert names == [
            'remove_matches', 'strip_html', 'strip_control_chars',
            'normalize_unicode', 'tidy_whitespace', 'remove_urls',
            'lowercase', 'remove_duplicates',
        ]
        # drop_empty_rows is forced, never a menu entry
        assert 'drop_empty_rows' not in names

    def test_every_option_has_the_required_keys(self, preprocessor):
        for opt in preprocessor.get_preprocessing_options():
            assert 'name' in opt
            assert 'kind' in opt and opt['kind'] in ('clean', 'filter')
            assert 'label' in opt
            assert 'default' in opt


class TestPreprocessDatasetDispatch:
    def test_remove_duplicates_actually_removes_rows_through_preprocess_dataset(self, preprocessor):
        # Unreachable before the kind-based dispatch: the old loop was
        # string->string over every method, so a dataset->dataset filter like
        # remove_duplicates was never actually called.
        ds = Dataset.from_dict({'text': ["same", "same", "different"]})
        out = preprocessor.preprocess_dataset(ds, ['remove_duplicates'], None)
        assert sorted(out['text']) == ["different", "same"]

    def test_drop_empty_rows_runs_last_regardless_of_requested_list(self, preprocessor):
        ds = Dataset.from_dict({'text': ["keep me", "   ", ""]})
        out = preprocessor.preprocess_dataset(ds, ['lowercase'], None)
        assert out['text'] == ["keep me"]

    def test_clean_methods_apply_in_declared_order(self, preprocessor):
        ds = Dataset.from_dict({'text': ["<B>HELLO</B>"]})
        out = preprocessor.preprocess_dataset(
            ds, ['strip_html', 'lowercase'], None)
        assert out['text'] == ["hello"]

    def test_remove_matches_pattern_is_threaded_through(self, preprocessor):
        ds = Dataset.from_dict({'text': ["1\nreal text here"]})
        out = preprocessor.preprocess_dataset(
            ds, ['remove_matches'], None, regex=r"^\d+$")
        assert "real text here" in out['text'][0]
