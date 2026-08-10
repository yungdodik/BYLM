"""Unit tests for backend.project.Project — the single owner of a project
folder's paths, config.json I/O, and checkpoint-selection rules.

Real tmp_path, no mocks, no Qt.
"""

import json

from backend.project import Project


class TestConfig:
    def test_read_config_missing_file_returns_empty(self, tmp_path):
        assert Project(tmp_path).read_config() == {}

    def test_read_config_corrupt_json_returns_empty(self, tmp_path):
        (tmp_path / 'config.json').write_text('{ not valid json')
        assert Project(tmp_path).read_config() == {}

    def test_update_config_merges_and_persists(self, tmp_path):
        project = Project(tmp_path)
        project.write_config({'a': 1})
        result = project.update_config({'b': 2})
        assert result == {'a': 1, 'b': 2}
        assert project.read_config() == {'a': 1, 'b': 2}

    def test_write_config_creates_parent_dirs(self, tmp_path):
        project = Project(tmp_path / 'nested' / 'proj')
        project.write_config({'x': 1})
        assert json.loads(project.config_file.read_text()) == {'x': 1}


class TestCheckpoints:
    def test_latest_checkpoint_ignores_best(self, tmp_path):
        ck = tmp_path / 'checkpoints'
        ck.mkdir()
        (ck / '3.pth').write_bytes(b'x')
        (ck / 'best.pth').write_bytes(b'x')
        project = Project(tmp_path)
        assert project.latest_checkpoint() == ck / '3.pth'

    def test_preferred_checkpoint_prefers_best(self, tmp_path):
        ck = tmp_path / 'checkpoints'
        ck.mkdir()
        (ck / '3.pth').write_bytes(b'x')
        (ck / 'best.pth').write_bytes(b'x')
        project = Project(tmp_path)
        assert project.preferred_checkpoint() == ck / 'best.pth'

    def test_preferred_checkpoint_falls_back_to_latest(self, tmp_path):
        ck = tmp_path / 'checkpoints'
        ck.mkdir()
        (ck / '2.pth').write_bytes(b'x')
        project = Project(tmp_path)
        assert project.preferred_checkpoint() == ck / '2.pth'

    def test_numbered_checkpoints_sorts_numerically(self, tmp_path):
        ck = tmp_path / 'checkpoints'
        ck.mkdir()
        for name in ('10.pth', '2.pth', 'best.pth'):
            (ck / name).write_bytes(b'x')
        project = Project(tmp_path)
        stems = [p.stem for p in project.numbered_checkpoints()]
        assert stems == ['2', '10']

    def test_epochs_completed_empty_folder_is_zero(self, tmp_path):
        assert Project(tmp_path).epochs_completed() == 0

    def test_epochs_completed_from_highest_numbered(self, tmp_path):
        ck = tmp_path / 'checkpoints'
        ck.mkdir()
        (ck / '4.pth').write_bytes(b'x')
        (ck / 'best.pth').write_bytes(b'x')
        assert Project(tmp_path).epochs_completed() == 5

    def test_has_checkpoint_false_when_no_checkpoints_dir(self, tmp_path):
        assert Project(tmp_path).has_checkpoint() is False


class TestTokenizer:
    def test_vocab_size_missing_metadata_is_none(self, tmp_path):
        assert Project(tmp_path).vocab_size() is None

    def test_vocab_size_reads_metadata(self, tmp_path):
        tok_dir = tmp_path / 'tokenizer'
        tok_dir.mkdir()
        (tok_dir / 'metadata.json').write_text(json.dumps({'vocab_size': 30000}))
        assert Project(tmp_path).vocab_size() == 30000


class TestDatasetIdentity:
    """spec §3.1 — every reader defaults so a project saved before these
    fields existed keeps working with no migration."""

    def test_defaults_on_a_project_with_no_identity_fields(self, tmp_path):
        project = Project(tmp_path)
        project.write_config({'dataset_name': 'wikitext-2'})   # a pre-existing project
        assert project.dataset_source() == 'hub'
        assert project.dataset_path() == ''
        assert project.dataset_columns() is None
        assert project.preprocess_methods() == []
        assert project.preprocess_regex() == ''

    def test_reads_local_identity_fields(self, tmp_path):
        project = Project(tmp_path)
        project.write_config({
            'dataset_source': 'local',
            'dataset_path': r'C:\notes',
            'dataset_columns': {'mode': 'plain', 'columns': ['text']},
            'preprocess_methods': ['strip_html', 'tidy_whitespace'],
            'preprocess_regex': r'^\d+$',
        })
        assert project.dataset_source() == 'local'
        assert project.dataset_path() == r'C:\notes'
        assert project.dataset_columns() == {'mode': 'plain', 'columns': ['text']}
        assert project.preprocess_methods() == ['strip_html', 'tidy_whitespace']
        assert project.preprocess_regex() == r'^\d+$'
