"""A dataset picked in the online browser must reach the loader intact.

Two naming schemes meet in DatasetManager. The curated catalog uses short keys
('wikitext-2') that carry the real id and config in their entry. The browser
hands back what the user picked, and a collection with several versions arrives
as 'id:config'. Without splitting that, the repo id reads
'wikitext:wikitext-2-raw-v1' and nothing loads — WikiText, C4 and GSM8K are all
multi-config, so this is a large share of the popular results, and neither half
of the feature owns the seam on its own.
"""
import pytest

from backend.dataset_manager import DatasetManager


@pytest.fixture
def manager():
    return DatasetManager()


def test_catalog_key_still_resolves_to_its_entry(manager):
    """The curated path must not regress: its key is NOT a repo id."""
    hf_id, config = manager._resolve_id('wikitext-2')
    assert hf_id == 'wikitext'
    assert config == 'wikitext-2-raw-v1'


def test_browsed_multi_config_id_is_split(manager):
    hf_id, config = manager._resolve_id('wikitext:wikitext-2-raw-v1')
    assert hf_id == 'wikitext', f'repo id still carries the version: {hf_id!r}'
    assert config == 'wikitext-2-raw-v1'


def test_browsed_single_config_id_passes_through(manager):
    hf_id, config = manager._resolve_id('tatsu-lab/alpaca')
    assert hf_id == 'tatsu-lab/alpaca'
    assert config is None


def test_owner_slash_name_is_not_mistaken_for_a_version(manager):
    """A '/' in a repo id must survive; only ':' separates the version."""
    hf_id, config = manager._resolve_id('roneneldan/TinyStories')
    assert hf_id == 'roneneldan/TinyStories'
    assert config is None


def test_explicit_config_wins(manager):
    hf_id, config = manager._resolve_id('wikitext:wikitext-2-raw-v1',
                                        config='wikitext-103-raw-v1')
    assert (hf_id, config) == ('wikitext', 'wikitext-103-raw-v1')


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
