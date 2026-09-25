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
