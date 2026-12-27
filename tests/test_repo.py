"""Things that must be true of the repository itself."""
import re
import subprocess

from conftest import ROOT, tool

TOOLS = ["analyze_reference", "index_clips", "assemble", "check", "edit", "talk", "fetch_reference", "doctor", "review", "recipe"]


def tracked():
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    return [ROOT / n for n in names if (ROOT / n).is_file()]


def test_no_personal_paths_secrets_or_media():
    bad = re.compile(r"/home/(?!runner)\w+/|/Users/\w+/|C:\\Users\\\w+|gh[pousr]_\w{20,}|sk-[\w-]{20,}|AKIA\w{16}|BEGIN \w* ?PRIVATE KEY")
    for f in tracked():
        assert f.suffix.lower() not in {".mov", ".wav", ".mp3", ".m4a"}, f
        if f.suffix in {".py", ".md", ".toml", ".json", ".yml", ".sh", ".ps1", ".txt", ".lock", ""}:
            assert not bad.search(f.read_text(encoding="utf-8")), f


def test_every_tool_fails_politely(tmp_path):
    for name in TOOLS:
        r = tool(name, "--no-such-flag", projects=tmp_path, ok=False)
        assert r["error"] and "Traceback" not in r["error"]
    r = tool("analyze_reference", tmp_path / "missing.mp4", "--project", "x", projects=tmp_path, ok=False)
    assert "No such file" in r["error"]


def test_docs_name_real_tools_and_commands():
    docs = [ROOT / "CLAUDE.md", ROOT / "README.md", *(ROOT / ".claude" / "commands").glob("*.md")]
    text = "\n".join(d.read_text(encoding="utf-8") for d in docs)
    for name in set(re.findall(r"\b(\w+)\.py\b", text)) - {"NAME", "make_example", "make_talk"}:
        assert (ROOT / "tools" / f"{name}.py").exists(), name
    for name in ("setup", "match", "notes", "talk", "check"):
        assert (ROOT / ".claude" / "commands" / f"{name}.md").exists() and f"/{name}" in text


def test_specialists_are_described_and_the_reviewer_stays_outside():
    agents = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / ".claude" / "agents").glob("*.md")}
    assert set(agents) == {"montage-editor", "vlog-editor", "talking-editor", "colourist", "reviewer"}
    for name, words in agents.items():
        assert words.startswith(f"---\nname: {name}\ndescription: ")
    tools = re.search(r"^tools: (.+)$", agents["reviewer"], re.M).group(1)
    assert tools == "Bash, Read" and "edit_plan" not in (ROOT / "tools" / "review.py").read_text(encoding="utf-8")


def test_self_test_render(tmp_path):
    assert tool("doctor", projects=tmp_path)["self_test"]["render"].startswith("1080x1920, 150 frames")
