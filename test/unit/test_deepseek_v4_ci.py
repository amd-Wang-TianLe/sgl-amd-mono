# SPDX-License-Identifier: Apache-2.0
"""The CI's entry of DeepSeek-V4-Pro (``scripts/ci/models.py``) and its serving tests: a
run dispatched with the model runs ``test/e2e/test_deepseek_v4_server.py`` -- three
classes, each on a server of its own -- and no automatic run does (the entry stays out
of the PR test, the nightly and the weekly run). No server, no GPU: the registry, the
matrices the two workflows build from it and what pytest collects from the file."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / "scripts/ci"
MODEL = "deepseek_v4"
SERVER_TESTS = "test/e2e/test_deepseek_v4_server.py"
CLASSES = ("TestMonokernelVerify", "TestMonokernelCheck", "TestMonokernelFault")
# with it the file's first class runs against a server that is already up, and the
# two classes that launch their own are skipped
SERVER_URL = "DEEPSEEK_V4_PRO_SERVER_URL"

if not (CI / "models.py").is_file() or not (ROOT / SERVER_TESTS).is_file():
    pytest.skip(
        "a tree without the CI's scripts or the serving tests", allow_module_level=True
    )


def _entry() -> dict:
    spec = importlib.util.spec_from_file_location("ci_models", CI / "models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MODELS[MODEL]


def _matrix(run: str, models: str = "") -> dict:
    """{model: its checks} of a nightly or weekly run, as nightly-amd.yml asks
    models.py for it (``models``: the dispatch's input)."""
    cmd = [sys.executable, str(CI / "models.py"), run]
    cmd += ["--models", models] if models else []
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT)
    return {job["model"]: job["checks"].split(",") for job in json.loads(out.stdout)}


def _pr_jobs(tmp_path, files, models: str = "") -> dict:
    """{model: its checks} of a PR test, as pr-test-amd.yml asks scope.py for it
    (``files``: the PR's changed files; ``models``: the dispatch's input)."""
    listed, out = tmp_path / "files.json", tmp_path / "scope.json"
    listed.write_text(
        json.dumps([{"filename": f, "status": "modified", "patch": ""} for f in files])
    )
    cmd = [sys.executable, str(CI / "scope.py"), "--files", str(listed)]
    cmd += ["--title", "[Fix] deepseek_v4: A change", "--pr-dir", str(ROOT)]
    cmd += ["--out", str(out)] + (["--models", models] if models else [])
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT, env=env)
    return {k: v["checks"] for k, v in json.loads(out.read_text())["models"].items()}


def _server_tests(checks) -> list:
    """The files a job's server-tests check hands pytest (``run_model.py``'s
    ``server_tests``: the entry's ``e2e_tests``; without any, the check is skipped)."""
    return list(_entry()["e2e_tests"]) if "server-tests" in checks else []


def test_the_entry_registers_the_serving_tests():
    assert _entry()["e2e_tests"] == [SERVER_TESTS]


@pytest.mark.parametrize("run", ["nightly", "weekly"])
def test_a_dispatched_run_of_the_model_runs_its_server_tests(run):
    assert _server_tests(_matrix(run, MODEL)[MODEL]) == [SERVER_TESTS]


def test_a_dispatched_pr_test_of_the_model_runs_its_server_tests(tmp_path):
    assert _server_tests(_pr_jobs(tmp_path, [], MODEL)[MODEL]) == [SERVER_TESTS]


def test_no_automatic_run_holds_the_model(tmp_path):
    """Deprecated on InferenceX: neither the nightly, nor the weekly run, nor the test
    of a PR that changes the package and its tests."""
    entry = _entry()
    assert entry.get("pr") is False
    assert not entry.get("nightly") and not entry.get("weekly")
    assert MODEL not in _matrix("nightly") and MODEL not in _matrix("weekly")
    changed = ["sgl_amd_mono/deepseek_v4/layer_launch.py", SERVER_TESTS]
    assert set(_pr_jobs(tmp_path, changed)) == {"common"}


def test_the_job_runs_the_files_three_classes():
    """What pytest collects from the files the job hands it: the three classes of the
    one file, each with a test."""
    files = _server_tests(_matrix("nightly", MODEL)[MODEL])
    assert files == [SERVER_TESTS]  # (pytest without a file would collect the tree)
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q"]
    cmd += ["-p", "no:cacheprovider", *files]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, (out.stdout + out.stderr)[-3000:]
    collected = {}
    for line in out.stdout.splitlines():
        if line.startswith(SERVER_TESTS + "::"):
            _, cls, test = line.split("::")
            collected.setdefault(cls, []).append(test)
    assert set(collected) == set(CLASSES)
    assert all(collected[cls] for cls in CLASSES)


def _recipe():
    spec = importlib.util.spec_from_file_location(
        "deepseek_v4_server_recipe", ROOT / "test/e2e/deepseek_v4_server.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkpoint(tmp_path, name, config, draft_folder=None):
    """A model directory: its config.json, and a ``<draft_folder>/config.json``."""
    root = tmp_path / name
    root.mkdir()
    if config is not None:
        (root / "config.json").write_text(json.dumps(config))
    if draft_folder:
        (root / draft_folder).mkdir()
        (root / draft_folder / "config.json").write_text("{}")
    return str(root)


# a target's config.json that SGLang's loader reads without a model's own code
PLAIN = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
# (config.json, a folder with a config of its own) -> whether SGLang finds a DSpark
# draft with the target's checkpoint
CHECKPOINTS = {
    "the draft bundled, marked in the config": (
        {**PLAIN, "dspark_block_size": 6},
        None,
        True,
    ),
    "the draft in a dspark/ subfolder": (PLAIN, "dspark", True),
    "both": ({**PLAIN, "dspark_markov_rank": 512}, "dspark", True),
    "no draft": (PLAIN, None, False),
    "a draft folder of another name": (PLAIN, "draft", False),
}


@pytest.mark.parametrize("which", sorted(CHECKPOINTS))
def test_a_model_directory_without_the_draft_is_said_before_a_server_is_launched(
    tmp_path, which
):
    """The serving tests' recipe names no draft checkpoint. A job whose variable names
    a local directory without the DSpark draft fails at its first launch with what the
    variable has to name -- and the rule is SGLang's own, held to its two functions
    here: a bundled draft marked in the target's config, or a ``dspark/`` subfolder."""
    from sglang.srt.arg_groups import speculative_hook
    from sglang.srt.hf_transformers import get_config
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    config, folder, found = CHECKPOINTS[which]
    path = _checkpoint(tmp_path, "checkpoint", config, folder)
    recipe = _recipe()
    assert recipe.DRAFT_SUBFOLDER == speculative_hook._DSPARK_DRAFT_SUBFOLDER
    # SGLang's own answer (``_handle_dspark``): the config, as its loader reads it,
    # marks a bundled draft, or the directory has the draft's subfolder
    sglang_finds = checkpoint_bundles_dspark_draft(
        get_config(path, trust_remote_code=True)
    ) or bool(speculative_hook._target_checkpoint_dspark_subfolder(path, None, None))
    assert sglang_finds is found
    problem = recipe.draft_checkpoint_problem(path)
    if found:
        assert problem is None
        return
    assert problem.startswith(
        "DEEPSEEK_V4_PRO_MODEL_PATH has to name a checkpoint that carries the DSpark "
        "draft (for example deepseek-ai/DeepSeek-V4-Pro-0813)"
    )
    assert path in problem and "dspark/" in problem


def test_what_this_check_cannot_read_is_left_to_sglang(tmp_path):
    """Not a local directory: SGLang resolves the name, and its draft, at the start.
    A directory whose config SGLang's loader does not read: the server says so."""
    recipe = _recipe()
    assert recipe.draft_checkpoint_problem("deepseek-ai/DeepSeek-V4-Pro-0813") is None
    assert recipe.draft_checkpoint_problem(_checkpoint(tmp_path, "empty", None)) is None
    unknown = _checkpoint(tmp_path, "unknown", {"model_type": "no such model"})
    assert recipe.draft_checkpoint_problem(unknown) is None
    assert recipe.MODEL == os.environ.get(
        "DEEPSEEK_V4_PRO_MODEL_PATH", "deepseek-ai/DeepSeek-V4-Pro-0813"
    )


def test_the_serving_tests_launch_nothing_on_a_directory_without_the_draft(
    tmp_path, monkeypatch
):
    """The file's servers are all launched by its ``_launch``: on a model directory
    without the draft it raises what the variable has to name, and starts no server;
    on one with the draft it launches."""
    monkeypatch.syspath_prepend(str(ROOT / "test/e2e"))
    spec = importlib.util.spec_from_file_location(
        "deepseek_v4_serving_tests", ROOT / SERVER_TESTS
    )
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    launched = []
    monkeypatch.setattr(
        tests, "popen_launch_server", lambda *a, **kw: launched.append(a[0])
    )
    without = _checkpoint(tmp_path, "without", PLAIN)
    monkeypatch.setattr(tests, "MODEL", without)
    with pytest.raises(RuntimeError, match="has to name a checkpoint that carries"):
        tests._launch()
    assert launched == []
    bundled = _checkpoint(tmp_path, "bundled", {**PLAIN, "dspark_block_size": 6})
    monkeypatch.setattr(tests, "MODEL", bundled)
    tests._launch()
    assert launched == [bundled]


def test_the_job_names_no_server_that_is_already_up():
    """``TestMonokernelCheck`` and ``TestMonokernelFault`` launch their own servers and
    are skipped where the URL of a server that is already up is given: nothing of the
    CI gives one, and the file reads the variable for that skip alone."""
    named = [
        str(path.relative_to(ROOT))
        for folder in (CI, ROOT / ".github/workflows")
        if folder.is_dir()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and SERVER_URL in path.read_text(errors="replace")
    ]
    assert named == []
    assert SERVER_URL in (ROOT / SERVER_TESTS).read_text()
