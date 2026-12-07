# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read a repository's ``.github/physicsnemo-ci.toml`` for the shared CI.

Standard library only: the ``read-ci-config`` action runs this file directly,
without installing the package.

Every key is optional; ``SCHEMA`` holds the defaults. Unknown sections or
keys, and values of the wrong type, are errors. Prints one ``key=value`` line
per output, the format of ``$GITHUB_OUTPUT``. Cache-key prefixes are derived
from the environment, so every workflow that reads the same file agrees on
them. Triggers and cron schedules cannot live here: GitHub reads them from the
calling workflow.

Example (physicsnemo)::

    [environment]
    python = "3.12"
    uv = "0.13.5"
    container = "nvidia/cuda:13.3.1-devel-ubuntu24.04"
    shm-size = "2g"
    extras = ["cu13", "nn-extras"]
    cache-version = "torch2.13"     # change to start the uv cache from empty

    [runners]
    build = "linux-amd64-cpu8"
    gpu = "linux-amd64-gpu-h100-latest-1"
    multigpu = "linux-amd64-gpu-h100-latest-2"

    [tests]
    paths = []                      # pytest's own default (testpaths / rootdir)
    ignore = ["*docs*", "*examples*"]
    doctest-paths = ["physicsnemo/"]
    doctest-ignore = ["*internal*", "*experimental*"]
    ci-data = true                  # download the Hugging Face CI dataset

    [coverage]
    omit = ["*test*", "*internal*", "*experimental*"]
    fail-under = 70

    [multigpu]
    enabled = true
    label = "ci:multi-gpu"          # PR label that opts in to multi-GPU runs
    nproc = 2

    [timeouts]                      # minutes
    build = 60
    testmon = 180
    coverage = 240
    reports = 15
    multigpu-dynamic = 45
    multigpu-static = 90
    test = 15                       # per test
"""

import argparse
import hashlib
import sys
import tomllib
from pathlib import Path

SCHEMA = {
    "environment": {
        "python": "3.12",
        "uv": "0.13.5",
        "container": "nvidia/cuda:13.3.1-devel-ubuntu24.04",
        "shm-size": "2g",
        "extras": [],
        "cache-version": "1",
    },
    "runners": {
        "build": "linux-amd64-cpu8",
        "gpu": "linux-amd64-gpu-h100-latest-1",
        "multigpu": "linux-amd64-gpu-h100-latest-2",
    },
    "tests": {
        "paths": [],
        "ignore": [],
        "doctest-paths": [],
        "doctest-ignore": [],
        "ci-data": False,
    },
    "coverage": {
        "omit": [],
        "fail-under": 0,
    },
    "multigpu": {
        "enabled": False,
        "label": "ci:multi-gpu",
        "nproc": 2,
    },
    "timeouts": {
        "build": 60,
        "testmon": 180,
        "coverage": 240,
        "reports": 15,
        "multigpu-dynamic": 45,
        "multigpu-static": 90,
        "test": 15,
    },
}


def _check(where: str, value, default) -> None:
    if isinstance(default, bool):
        ok = type(value) is bool
    elif isinstance(default, int):
        ok = type(value) is int and value >= 0
    elif isinstance(default, list):
        ok = isinstance(value, list) and all(
            isinstance(v, str) and v and not any(c.isspace() for c in v) for v in value
        )
    else:
        ok = isinstance(value, str) and bool(value) and "\n" not in value
    if not ok:
        kind = {
            bool: "true or false",
            int: "a non-negative integer",
            list: "a list of strings without spaces",
        }
        raise ValueError(
            f"{where} must be {kind.get(type(default), 'a non-empty string')}"
        )


def load(path: Path) -> dict[str, dict]:
    """Return the settings in ``path`` merged over ``SCHEMA``.

    A missing file gives the defaults.
    """
    data = tomllib.loads(path.read_text()) if path.is_file() else {}
    config = {section: dict(keys) for section, keys in SCHEMA.items()}
    for section, keys in data.items():
        if section not in SCHEMA or not isinstance(keys, dict):
            raise ValueError(f"{path}: unknown section [{section}]")
        for key, value in keys.items():
            if key not in SCHEMA[section]:
                raise ValueError(f"{path}: unknown key {section}.{key}")
            _check(f"{path}: {section}.{key}", value, SCHEMA[section][key])
            config[section][key] = value
    for key, value in [
        *config["timeouts"].items(),
        ("nproc", config["multigpu"]["nproc"]),
    ]:
        if value == 0:
            raise ValueError(f"{path}: {key} must be positive")
    if not 0 <= config["coverage"]["fail-under"] <= 100:
        raise ValueError(f"{path}: coverage.fail-under must be 0-100")
    return config


def outputs(config: dict[str, dict]) -> dict[str, str]:
    """Flatten ``config`` into the ``read-ci-config`` action's outputs."""
    env, tests = config["environment"], config["tests"]
    cov, mgpu, t = config["coverage"], config["multigpu"], config["timeouts"]
    container_id = env["container"].rsplit("/", 1)[-1].replace(":", "")
    extras = ",".join(env["extras"])
    extras_hash = hashlib.sha256(extras.encode()).hexdigest()[:8]
    base = f"{container_id}-py{env['python']}"
    doctest = []
    if tests["doctest-paths"]:
        doctest = ["--doctest-modules", *tests["doctest-paths"]]
        doctest += [f"--ignore-glob={g}" for g in tests["doctest-ignore"]]
    return {
        "python": env["python"],
        "uv": env["uv"],
        "container": env["container"],
        "container-options": f"--shm-size={env['shm-size']}",
        "extras": extras,
        "runner-build": config["runners"]["build"],
        "runner-gpu": config["runners"]["gpu"],
        "runner-multigpu": config["runners"]["multigpu"],
        "uv-cache-key-prefix": (
            f"uv-cache-{base}-uv{env['uv']}-{env['cache-version']}-{extras_hash}"
        ),
        "testmon-cache-key-prefix": f"testmon-{base}-{extras_hash}",
        "coverage-cache-key-prefix": f"coverage-{base}-{extras_hash}",
        "jit-cache-key-prefix": f"jit-cache-{base}",
        "pytest-args": " ".join(
            [*tests["paths"], *(f"--ignore-glob={g}" for g in tests["ignore"])]
        ),
        "doctest-args": " ".join(doctest),
        "ci-data": str(tests["ci-data"]).lower(),
        "coverage-omit-args": " ".join(f"--omit={g}" for g in cov["omit"]),
        "coverage-fail-under": str(cov["fail-under"]),
        "multigpu": str(mgpu["enabled"]).lower(),
        "multigpu-label": mgpu["label"],
        "multigpu-nproc": str(mgpu["nproc"]),
        **{f"timeout-{k}": str(v) for k, v in t.items() if k != "test"},
        "test-seconds": str(t["test"] * 60),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path", nargs="?", default=".github/physicsnemo-ci.toml", type=Path
    )
    args = parser.parse_args(argv)
    try:
        print("\n".join(f"{k}={v}" for k, v in outputs(load(args.path)).items()))
    except (ValueError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
