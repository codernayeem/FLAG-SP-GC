import ast
import json

from flag.kaggle import push


def test_kernel_metadata_is_private_and_attaches_code(monkeypatch):
    monkeypatch.setattr(push, "username", lambda: "someone")
    meta = push.kernel_metadata("extract-faces", "t4", True, ["flag27-code", "other/ds"])
    assert meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true"
    assert meta["id"] == "someone/flag27-extract-faces"
    assert meta["dataset_sources"] == ["someone/flag27-code", "other/ds"]
    cpu = push.kernel_metadata("cpu-job", "cpu", False, [])
    assert cpu["enable_gpu"] == "false" and cpu["enable_internet"] == "false"


def test_launcher_renders_to_valid_python():
    text = push.render_launcher("flag.jobs.smoke", ["--x", "1"], data=True)
    ast.parse(text)
    assert "__JOB_MODULE__" not in text and "__JOB_ARGS__" not in text
    assert json.dumps(["--x", "1"]) in text
    no_data = push.render_launcher("flag.jobs.smoke", [], data=False)
    assert 'if "":' in no_data


def test_resume_attaches_kernel_and_sets_env(monkeypatch):
    monkeypatch.setattr(push, "username", lambda: "someone")
    meta = push.kernel_metadata("voices-r2", "t4", True, ["flag27-code"], ["flag27-voices"])
    assert meta["kernel_sources"] == ["someone/flag27-voices"]
    text = push.render_launcher(
        "flag.jobs.extract_voices", [], data=True, resume="someone/flag27-voices"
    )
    assert 'find_input("flag27-voices")' in text and "FLAG_RESUME" in text


def test_resume_into_same_kernel_refused(monkeypatch):
    import pytest

    monkeypatch.setattr(push, "username", lambda: "someone")
    with pytest.raises(ValueError):
        push.push("voices", "m", [], resume_from="flag27-voices", dry_run=True)
