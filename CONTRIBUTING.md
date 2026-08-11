# Contributing to BYLM

Thanks for considering a contribution. BYLM is a solo-maintained, alpha-stage
project (v0.22.15-alpha, 682 tests passing) — bug reports, small fixes, and
focused PRs are all genuinely welcome.

## Before you start

For anything bigger than a small fix (a new feature, a UI change, a refactor),
please [open an issue](https://github.com/yungdodik/BYLM/issues) first to
discuss the approach. It saves both of us from wasted work if the direction
doesn't fit.

For small fixes (typos, obvious bugs, docs), just open a PR directly.

## Development setup

```bash
git clone https://github.com/yungdodik/BYLM.git
cd BYLM
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch first — see the
[README install section](README.md#from-source--any-platform).

Run the app locally with:

```bash
python main.py
```

## Running tests

```bash
python -m pytest tests/
```

Please run the test suite before opening a PR. If you're adding a feature,
add or update tests under `tests/` to cover it.

## Code overview

Before diving in, read:

- [`docs/architecture.md`](docs/architecture.md) — data flow, backend
  modules, and the workflow-gating rules between the eight app steps
- [`docs/ui-spec.md`](docs/ui-spec.md) — screens, theme tokens, navigation

## Pull request guidelines

- Keep PRs focused on one change — easier to review, easier to merge
- Update `docs/` if your change affects app behavior described there
- Describe *what* changed and *why* in the PR description, not just *what*
- Link the issue your PR addresses, if one exists

## Reporting bugs

Please include:

- Your OS and Python version
- CPU-only or GPU (and CUDA version, if applicable)
- Steps to reproduce
- What you expected vs. what happened
- Any relevant log output or screenshots

## Good first issues

Issues labeled [`good first issue`](https://github.com/yungdodik/BYLM/labels/good%20first%20issue)
are a good place to start if you're new to the codebase.

## License

By contributing, you agree your contributions are licensed under the
project's [GPL-3.0 license](LICENSE).
