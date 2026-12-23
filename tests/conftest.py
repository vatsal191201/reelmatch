import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]


def tool(name, *args, projects, ok=True):
    """Run a tool the way Claude does and return its JSON."""
    p = subprocess.run([sys.executable, str(ROOT / "tools" / f"{name}.py"), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "REELMATCH_PROJECTS": str(projects)})
    out = json.loads(p.stdout)  # stdout must be exactly one JSON object
    assert out["ok"] is ok and (p.returncode == 0) is ok, p.stdout + p.stderr[-2000:]
    return out


@pytest.fixture(scope="session")
def example(tmp_path_factory, worker_id):
    """The full /match flow on the synthetic example, run once and shared by all test workers."""
    if worker_id == "master":
        return build_example(tmp_path_factory.mktemp("example"))
    base = tmp_path_factory.getbasetemp().parent / "example"
    with FileLock(str(base) + ".lock"):
        done = Path(str(base) + ".json")
        if not done.exists():
            base.mkdir()
            done.write_text(json.dumps(build_example(base), default=str))
    e = json.loads(done.read_text())
    return {**e, **{k: Path(e[k]) for k in ("base", "projects", "dir")}}


def build_example(base):
    import make_example
    truth = make_example.reference(base / "reference.mp4")
    make_example.clips(base / "clips")
    projects = base / "projects"
    analysis = tool("analyze_reference", base / "reference.mp4", "--project", "demo", projects=projects)
    index = tool("index_clips", base / "clips", "--project", "demo", projects=projects)
    made = tool("assemble", "--project", "demo", "--text", "t1=Slow mornings", "--text", "t2=one bag\\nzero rush", "--text", "t3=COME ALONG",
                "--draft", projects=projects)
    return {"base": base, "projects": projects, "truth": truth, "analysis": analysis, "index": index, "made": made, "dir": projects / "demo"}


@pytest.fixture
def small(example, tmp_path, monkeypatch):
    """A private copy of the example project with a small canvas, so note tests render quickly."""
    from rm_core.plan import Project, read_json, write_json
    monkeypatch.setenv("REELMATCH_PROJECTS", str(tmp_path))
    shutil.copytree(example["dir"], tmp_path / "demo")
    p = tmp_path / "demo" / "edits" / "v1" / "edit_plan.json"
    plan = read_json(p)
    plan["output"].update(width=270, height=480)
    write_json(p, plan)
    return Project("demo")
