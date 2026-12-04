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

## Dependencies and referenced tools

`nvidia-physicsnemo-testing` depends only on `pytest`, `torch`, `numpy`, and
`packaging`, and imports no PhysicsNeMo library at import time, so it installs
and runs its own test suite without one. Helpers that take a `Module` import
`physicsnemo.core` when called.

The composite actions in `.github/actions/` do not vendor any third-party code.
When they run in a caller's CI they use or install:

* GitHub actions `actions/cache` (restore and save) and
  `actions/upload-artifact`
* `uv`, installed from `astral.sh`
* `huggingface_hub` and `click`, to download the CI test data
* Ubuntu packages for the GPU runners: build toolchain (`build-essential`,
  `cmake`, `pkg-config`), `python3`, `git`, `gh`, `curl`, `zstd`, `gpg`, and
  X/OpenGL libraries for offscreen rendering (`xvfb`, `libgl1`, `libglu1-mesa`,
  `libxrender1`, `libxext6`, `libsm6`)
* the caller repo's own `.github/ci-requirements.txt` and `.lock` (installed by
  `setup-uv-env`)

Each keeps its own license. The actions publish nothing beyond CI-run artifacts
and caches (JUnit XML, coverage data, and `actions/cache` entries); no
packages, binaries, releases, or test fixtures.

## Notice and disclaimer

The `download-ci-data` action downloads PhysicsNeMo CI test data from a Hugging
Face dataset, and `setup-uv-env` installs the caller's dependencies.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts
> with external materials. Those retrieved materials are not distributed with this
> software and are governed solely by separate terms, conditions and licenses. You are
> solely responsible for finding, reviewing and complying with all applicable terms,
> conditions, and licenses, and for verifying the security, integrity and suitability
> of any retrieved materials for your specific use case. This software is provided "AS
> IS", without warranty of any kind. The author makes no representations or warranties
> regarding any retrieved materials, and assumes no liability for any losses, damages,
> liabilities or legal consequences from your use or inability to use this software or
> any retrieved materials. Use this software and the retrieved materials at your own
> risk.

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
