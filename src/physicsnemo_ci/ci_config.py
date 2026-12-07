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

Prints one ``key=value`` line per setting, the format of ``$GITHUB_OUTPUT``.
Job timeouts are in minutes; ``test`` (the per-test timeout) is also given in
minutes in the file and printed as ``test-seconds`` for ``pytest --timeout``.
"""

import argparse
import sys
import tomllib
from pathlib import Path

DEFAULT_TIMEOUTS = {
    "build": 60,
    "testmon": 180,
    "coverage": 240,
    "reports": 15,
    "test": 15,
}


def load(path: Path) -> dict[str, int]:
    """Return the timeouts in ``path`` merged over the defaults.

    A missing file gives the defaults. Unknown sections or keys and values
    that are not positive integers raise ``ValueError``.
    """
    data = tomllib.loads(path.read_text()) if path.is_file() else {}
    unknown = set(data) - {"timeouts"}
    if unknown:
        raise ValueError(f"{path}: unknown section(s) {sorted(unknown)}")
    timeouts = dict(DEFAULT_TIMEOUTS)
    for key, value in data.get("timeouts", {}).items():
        if key not in DEFAULT_TIMEOUTS:
            raise ValueError(f"{path}: unknown key timeouts.{key}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path}: timeouts.{key} must be a positive integer")
        timeouts[key] = value
    return timeouts


def outputs(timeouts: dict[str, int]) -> list[str]:
    """Format ``timeouts`` as ``$GITHUB_OUTPUT`` lines."""
    lines = [f"{k}={v}" for k, v in timeouts.items() if k != "test"]
    return lines + [f"test-seconds={timeouts['test'] * 60}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path", nargs="?", default=".github/physicsnemo-ci.toml", type=Path
    )
    args = parser.parse_args(argv)
    try:
        print("\n".join(outputs(load(args.path))))
    except (ValueError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
