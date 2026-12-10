# physicsnemo-testing

Shared pytest plugin, test helpers, CI checks, and CI actions for the PhysicsNeMo
libraries. Installed from git as a development dependency; not published to PyPI.

```toml
[dependency-groups]
dev = [
  "nvidia-physicsnemo-testing @ git+https://github.com/NVIDIA/physicsnemo-testing@main",
]
```

```python
# conftest.py
pytest_plugins = ["physicsnemo.testing.pytest_plugin"]
```

Depends on `pytest`, `torch`, `numpy`, and `packaging`. The CI actions in
`.github/actions/` install their tools (`uv`, `huggingface_hub`, runner packages)
at run time; nothing third-party is vendored here.

## Reusable CI workflows

A library keeps its CI settings in `.github/physicsnemo-ci.toml` (keys and
defaults are in `src/physicsnemo_ci/ci_config.py`) and calls the workflows in
`.github/workflows/` from short files that hold only the triggers, concurrency
group, and permissions. Each workflow starts with the caller to copy.

| Workflow | What it runs |
| --- | --- |
| `pr.yml` | Tests a pull request affects (testmon) and the coverage gate |
| `nightly.yml` | Every test; saves the caches and baselines `pr.yml` restores |
| `multigpu.yml` | The `multigpu_static` and `multigpu_dynamic` test streams |
| `testmon-refresh.yml` | Updates the testmon database after a merge to `main` |
| `merge-queue-passthrough.yml` | Passes the `pr.yml` checks on merge queue commits |

Pin the workflows to a release tag. The library provides `uv.lock` and the
coverage settings in `test/coverage.pytest.rc`, `test/coverage.docstring.rc`,
and `test/coverage.multigpu.rc`.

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

See [CONTRIBUTING.md](CONTRIBUTING.md) (DCO sign-off required). Apache 2.0; see
[LICENSE](LICENSE).
