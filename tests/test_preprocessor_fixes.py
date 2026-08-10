"""
Regression tests for preprocessor fixes ported from the cross-check audit:
- every option in PREPROCESS_OPTIONS maps to a real callable (no silent no-op)
- preview_preprocessing change tracking (no over-report)
"""

from backend import dataset_preprocessor as pp
from backend.dataset_preprocessor import PREPROCESS_OPTIONS



def test_every_advertised_method_is_implemented():
    # Each option offered in the UI must map to a real callable — otherwise it's
    # a silent no-op (the #6 bug this regression test was originally written for).
    for opt in PREPROCESS_OPTIONS:
        assert callable(getattr(pp, opt['name'], None)), opt['name']


def test_preview_change_tracking_no_overreport():
    # The second identical method is a no-op and must NOT be recorded again.
    result = pp.preview_preprocessing("<b>Hi</b>", ["strip_html", "strip_html"])
    assert result["changes"] == ["strip_html"]


def test_preview_survives_the_recommended_preset():
    # remove_duplicates is a dataset->dataset filter AND default-on, so the
    # whole "Clean it up" preset used to raise here and blank the preview pane.
    defaults = [o['name'] for o in PREPROCESS_OPTIONS if o['default']]
    assert 'remove_duplicates' in defaults
    result = pp.preview_preprocessing("<b>Hi</b>  there", defaults)
    assert result["after"] == "Hi there"
    assert 'remove_duplicates' not in result["changes"]
