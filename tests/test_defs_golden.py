"""
Golden-file safety net for ArchitectureBuilder's generated defs.py.

Pins the exact byte output of _gpt2_defs_content() for each base_source BEFORE
the templates move out of triple-quoted string literals into backend/templates/
(see backend/architecture_builder.py). If this test still passes after the
move, the refactor changed nothing about what gets written into a user's
project.
"""
from pathlib import Path

import pytest

from backend import architecture_builder

GOLDEN_DIR = Path(__file__).parent / 'golden'
BASE_SOURCES = ('scratch', 'checkpoint', 'hf')


@pytest.mark.parametrize('base_source', BASE_SOURCES)
def test_defs_content_matches_golden(base_source):
    golden_path = GOLDEN_DIR / f'defs_{base_source}.py.txt'
    # Default newline handling (translate CRLF -> \n), NOT newline='': git
    # checks these out with Windows line endings on a fresh clone, and the
    # templates are read the same translating way, so both sides are \n.
    expected = golden_path.read_text(encoding='utf-8')
    actual = architecture_builder._gpt2_defs_content(base_source)
    assert actual == expected


@pytest.mark.parametrize('base_source', BASE_SOURCES)
def test_defs_content_compiles(base_source):
    src = architecture_builder._gpt2_defs_content(base_source)
    compile(src, '<defs>', 'exec')  # syntax-checks only; never exec generated code


def test_spec_ships_the_templates():
    spec_text = (Path(__file__).parent.parent / 'BYLM.spec').read_text(encoding='utf-8')
    assert 'backend/templates' in spec_text or 'backend' + '\\templates' in spec_text \
        or "'templates'" in spec_text, (
        "BYLM.spec must ship backend/templates/*.py as datas, or a frozen build "
        "generates a truncated defs.py and training silently fails."
    )


def test_all_templates_compile():
    templates_dir = Path(__file__).parent.parent / 'backend' / 'templates'
    files = sorted(templates_dir.glob('*.py'))
    assert files, "backend/templates/ should contain the defs.py template pieces"
    for f in files:
        compile(f.read_text(encoding='utf-8'), str(f), 'exec')
