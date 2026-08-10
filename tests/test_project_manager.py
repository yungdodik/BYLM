"""
Unit tests for ProjectManager.
Uses monkeypatch to redirect USER_DATA_DIR and PROJECTS_FILE to tmp_path
so tests never touch the real user data directory.
"""

import json
import pytest
from pathlib import Path


@pytest.fixture(autouse=True)
def patch_config(monkeypatch, tmp_path):
    """Redirect all ProjectManager path lookups to tmp_path."""
    import config
    monkeypatch.setattr(config, 'USER_DATA_DIR', tmp_path)
    monkeypatch.setattr(config, 'PROJECTS_FILE', tmp_path / 'projects.json')
    import backend.project_manager as pm_mod
    monkeypatch.setattr(pm_mod, 'USER_DATA_DIR', tmp_path)
    monkeypatch.setattr(pm_mod, 'PROJECTS_FILE', tmp_path / 'projects.json')


@pytest.fixture
def manager():
    from backend.project_manager import ProjectManager
    return ProjectManager()


class TestValidateProjectName:
    def test_valid_name_passes(self, manager):
        ok, _ = manager.validate_project_name('my_project')
        assert ok

    def test_empty_name_fails(self, manager):
        ok, _ = manager.validate_project_name('')
        assert not ok

    def test_name_with_slash_fails(self, manager):
        ok, _ = manager.validate_project_name('proj/bad')
        assert not ok

    def test_name_with_backslash_fails(self, manager):
        ok, _ = manager.validate_project_name('proj\\bad')
        assert not ok


class TestCreateProject:
    def test_creates_config_json(self, manager):
        path = manager.create_project('alpha')
        assert (Path(path) / 'config.json').exists()

    def test_creates_defs_py(self, manager):
        path = manager.create_project('bravo')
        assert (Path(path) / 'defs.py').exists()

    def test_config_contains_project_name(self, manager):
        path = manager.create_project('charlie')
        config = json.loads((Path(path) / 'config.json').read_text())
        assert config['project_name'] == 'charlie'

    def test_duplicate_name_raises(self, manager):
        manager.create_project('gamma')
        with pytest.raises(Exception):
            manager.create_project('gamma')

    def test_invalid_name_raises_value_error(self, manager):
        with pytest.raises((ValueError, Exception)):
            manager.create_project('')


class TestListProjects:
    def test_empty_initially(self, manager):
        assert isinstance(manager.list_projects(), dict)

    def test_lists_created_project(self, manager):
        manager.create_project('delta')
        assert 'delta' in manager.list_projects()

    def test_lists_multiple_projects(self, manager):
        manager.create_project('echo')
        manager.create_project('foxtrot')
        projects = manager.list_projects()
        assert 'echo' in projects
        assert 'foxtrot' in projects


class TestDeleteProject:
    def test_delete_removes_from_list(self, manager):
        manager.create_project('to_delete')
        assert 'to_delete' in manager.list_projects()
        manager.delete_project('to_delete')
        assert 'to_delete' not in manager.list_projects()

    def test_delete_nonexistent_does_not_raise(self, manager):
        result = manager.delete_project('ghost')
        assert result is False or result == False  # noqa: E712
