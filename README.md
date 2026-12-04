# physicsnemo-testing

Shared test and CI infrastructure for the PhysicsNeMo libraries
(`NVIDIA/physicsnemo` and the libraries split out of it: `core`, `mesh`,
`domain-parallel`, `models`, `diffusion`, `datapipes`, and `ops`). Installed
from git as a development dependency; never published to PyPI and never shipped
inside `nvidia-physicsnemo`.

## What's here

* `src/physicsnemo/testing/pytest_plugin.py`: shared pytest options, markers,
  `requires_module`, device/seed/dynamo fixtures, and an autouse fixture that
  cleans up leaked `torch.distributed` process groups.
* `src/physicsnemo/testing/common/`: model validators (checkpoint, forward
  accuracy, AMP/JIT/compile/CUDA graphs, ONNX).
* `src/physicsnemo/testing/plugins/`: multi-GPU fixtures, loaded with
  `--multigpu-static`.
* `ci_tests/`: license-header check, docstring coverage, and the import-linter
  contract.
* `.github/actions/`: composite actions (`setup-uv-env`, `bootstrap-cudnn-ci`,
  `download-ci-data`, `replace-cache`, `run-multigpu-tests`).
* `tests/`: self-tests.

## Use it in a library repo

Add the git dependency to `pyproject.toml` (pin to a release tag once one
exists):

```toml
[dependency-groups]
dev = [
  "nvidia-physicsnemo-testing @ git+https://github.com/NVIDIA/physicsnemo-testing@main",
]
```

Load the plugin in the repository's root `conftest.py`:

```python
pytest_plugins = ["physicsnemo.testing.pytest_plugin"]
```

Import helpers in tests from `physicsnemo.testing`:

```python
from physicsnemo.testing import common
from physicsnemo.testing.pytest_plugin import requires_module
```

Reference output files for `validate_forward_accuracy` and related helpers
resolve relative to `<rootdir>/test`.

## Dependencies

`nvidia-physicsnemo-testing` depends only on `pytest`, `torch`, `numpy`, and
`packaging`. It imports no PhysicsNeMo library at import time, so it installs
and runs its own test suite without one. Helpers that take a `Module` import
`physicsnemo.core` when called.

## History

This repository was extracted from `NVIDIA/physicsnemo` at commit `5d75b0c8`
(PRs #2361–#2368) using `physicsnemo-splitter`. The `monorepo/testing` branch
holds the filtered monorepo history. Some files (`pytest_plugin.py`, formerly
`test/conftest.py`, and parts of `common/`) start their history here at the
move; their earlier history remains in `NVIDIA/physicsnemo` (`git log --follow`
there). `.split/` records what this repository was synced from; do not edit it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Commits require a DCO sign-off
(`git commit -s`).

## License

Apache License 2.0; see [LICENSE](LICENSE).
