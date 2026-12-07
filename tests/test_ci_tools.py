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

"""Tests for the CI checks in physicsnemo_ci."""

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from physicsnemo_ci import header_check

TEMPLATE = (Path(header_check.__file__).parent / "copyright.txt").read_text()


def _run(module, *args, cwd):
    return subprocess.run(
        [sys.executable, "-m", f"physicsnemo_ci.{module}", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_header_check_accepts_template_and_rejects_missing(tmp_path):
    (tmp_path / "good.py").write_text(TEMPLATE + "\nx = 1\n")
    (tmp_path / "bad.py").write_text("x = 1\n")
    ok = _run("header_check", "good.py", cwd=tmp_path)
    assert ok.returncode == 0, ok.stdout
    bad = _run("header_check", "good.py", "bad.py", cwd=tmp_path)
    assert bad.returncode == 1
    assert "bad.py" in bad.stdout


def test_docstring_coverage_uses_baseline_relative_to_cwd():
    pytest.importorskip("interrogate")
    # interrogate truncates long paths in its report headers, so keep the root short.
    tmp_path = Path(tempfile.mkdtemp(dir="/tmp"))
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def undocumented():\n    pass\n")
    baseline = Path("ci") / "baseline.txt"
    (tmp_path / "ci").mkdir()

    new = _run(
        "check_docstring_coverage",
        "--baseline",
        str(baseline),
        "pkg/mod.py",
        cwd=tmp_path,
    )
    assert new.returncode == 1
    assert "undocumented" in new.stdout

    gen = _run(
        "check_docstring_coverage",
        "--baseline",
        str(baseline),
        "--exclude",
        "^ci/",
        "--generate-baseline",
        cwd=tmp_path,
    )
    assert gen.returncode == 0, gen.stderr
    assert "pkg/mod.py:undocumented" in (tmp_path / baseline).read_text()

    known = _run(
        "check_docstring_coverage",
        "--baseline",
        str(baseline),
        "pkg/mod.py",
        cwd=tmp_path,
    )
    assert known.returncode == 0, known.stdout


def test_ci_config_defaults_overrides_and_errors(tmp_path):
    from physicsnemo_ci import ci_config

    assert ci_config.load(tmp_path / "missing.toml") == ci_config.DEFAULT_TIMEOUTS

    cfg = tmp_path / "physicsnemo-ci.toml"
    cfg.write_text("[timeouts]\ntestmon = 120\ntest = 10\n")
    lines = ci_config.outputs(ci_config.load(cfg))
    assert "testmon=120" in lines and "build=60" in lines
    assert "test-seconds=600" in lines and not any(x.startswith("test=") for x in lines)

    for bad in (
        "[timeouts]\ntestmon = 0\n",
        '[timeouts]\ntestmon = "3h"\n',
        "[timeouts]\ntestmn = 5\n",
        "[jobs]\n",
    ):
        cfg.write_text(bad)
        with pytest.raises(ValueError):
            ci_config.load(cfg)
        assert _run("ci_config", str(cfg), cwd=tmp_path).returncode == 1
