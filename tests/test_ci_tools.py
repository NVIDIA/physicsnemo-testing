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

import re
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

    defaults = ci_config.outputs(ci_config.load(tmp_path / "missing.toml"))
    assert defaults["timeout-testmon"] == "180" and defaults["test-seconds"] == "900"
    assert defaults["pytest-args"] == "" and defaults["doctest-args"] == ""
    assert defaults["ci-data"] == "false" and defaults["multigpu"] == "false"

    cfg = tmp_path / "physicsnemo-ci.toml"
    cfg.write_text(
        "[environment]\n"
        'container = "nvidia/cuda:13.3.1-devel-ubuntu24.04"\n'
        'extras = ["cu13", "nn-extras"]\n'
        "[tests]\n"
        'paths = ["test"]\n'
        'ignore = ["*docs*"]\n'
        'doctest-paths = ["src/physicsnemo"]\n'
        'doctest-ignore = ["*internal*"]\n'
        "ci-data = true\n"
        "[coverage]\n"
        'omit = ["*test*"]\n'
        "fail-under = 70\n"
        "[timeouts]\n"
        "testmon = 120\n"
        "test = 10\n"
    )
    out = ci_config.outputs(ci_config.load(cfg))
    assert out["extras"] == "cu13,nn-extras"
    assert out["container-options"] == "--shm-size=2g"
    assert (
        out["jit-cache-key-prefix"] == "jit-cache-cuda13.3.1-devel-ubuntu24.04-py3.12"
    )
    assert out["testmon-cache-key-prefix"].startswith(
        "testmon-cuda13.3.1-devel-ubuntu24.04-py3.12-"
    )
    assert out["pytest-args"] == "test --ignore-glob=*docs*"
    assert out["doctest-args"] == (
        "--doctest-modules src/physicsnemo --ignore-glob=*internal*"
    )
    assert out["coverage-omit-args"] == "--omit=*test*"
    assert out["coverage-fail-under"] == "70" and out["ci-data"] == "true"
    assert out["timeout-testmon"] == "120" and out["test-seconds"] == "600"
    # Other extras give other cache keys; cache-version only moves the uv key.
    assert out["uv-cache-key-prefix"] != defaults["uv-cache-key-prefix"]
    cfg.write_text('[environment]\ncache-version = "torch2.13"\n')
    bumped = ci_config.outputs(ci_config.load(cfg))
    assert "-uv0.13.5-torch2.13-" in bumped["uv-cache-key-prefix"]
    assert bumped["testmon-cache-key-prefix"] == defaults["testmon-cache-key-prefix"]

    # The action declares exactly the outputs the script prints.
    action = (
        Path(__file__).parents[1] / ".github/actions/read-ci-config/action.yml"
    ).read_text()
    for key in out:
        assert f"steps.read.outputs.{key} }}}}" in action

    # Each reusable workflow uses only outputs the script prints, and its
    # config job passes on every one it uses.
    for workflow in (Path(__file__).parents[1] / ".github/workflows").glob("*.yml"):
        text = workflow.read_text()
        for key in set(re.findall(r"needs\.config\.outputs\.([\w-]+)", text)):
            assert key in out, f"{workflow.name}: unknown output {key}"
            passed_on = f"{key}: ${{{{ steps.config.outputs.{key} }}}}"
            assert passed_on in text, f"{workflow.name}: config job omits {key}"

    for bad in (
        "[timeouts]\ntestmon = 0\n",
        '[timeouts]\ntestmon = "3h"\n',
        "[timeouts]\ntestmn = 5\n",
        "[jobs]\n",
        "[tests]\nci-data = 1\n",
        '[tests]\nignore = "*docs*"\n',
        '[tests]\nignore = ["a b"]\n',
        "[coverage]\nfail-under = 101\n",
        "[multigpu]\nnproc = 0\n",
    ):
        cfg.write_text(bad)
        with pytest.raises(ValueError):
            ci_config.load(cfg)
        assert _run("ci_config", str(cfg), cwd=tmp_path).returncode == 1
