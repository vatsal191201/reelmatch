"""Plain-English notes: every change is a version, and undo goes back."""
import pytest

import edit
from rm_core import notes
from rm_core.cli import ToolError
from rm_core.media import probe
from rm_core.plan import Project, read_json, total_frames, validate


def do(project, *lines):
    plan = project.load(1)
    said = [notes.apply(plan, read_json(project.index)["clips"], l) for l in lines]
    validate(plan)
    return plan, said


def test_change_render_undo(small):
    first = small.load(1)
    r = edit.change(small, ["swap 3", "text t1 size=x1.3"], "swap the third shot, bigger text", draft=True)
    assert r["version"] == 2 and small.current() == 2 and probe(r["video"])["width"] == 270
    now = small.load()
    assert now["shots"][2]["clip"]["path"] != first["shots"][2]["clip"]["path"]
    assert now["texts"][0]["size"] == pytest.approx(first["texts"][0]["size"] * 1.3, abs=1e-3)
    assert [s["start_frame"] for s in now["shots"]] == [s["start_frame"] for s in first["shots"]]
    assert [s["clip"] for i, s in enumerate(now["shots"]) if i != 2] == [s["clip"] for i, s in enumerate(first["shots"]) if i != 2]
    small.set_current(small.load()["parent"])  # what --undo does
    assert small.load() == first
    assert [h["current"] for h in edit.history(small)] == [True, False]


def test_failed_note_keeps_current_version(small):
    with pytest.raises(ToolError):
        edit.change(small, ["swap 99"])
    assert small.versions() == [1] and small.current() == 1


def test_shorter_keeps_rhythm_and_words(small):
    before = small.load(1)
    plan, _ = do(small, "shorter 6")
    assert 5.4 <= plan["duration"] <= 6.3
    lengths = [s["end_frame"] - s["start_frame"] for s in before["shots"]]
    assert all(s["end_frame"] - s["start_frame"] in lengths for s in plan["shots"])  # shots dropped, not squashed
    assert plan["shots"][0]["ref_shot"] == 1 and plan["shots"][-1]["ref_shot"] == 7
    assert len(plan["texts"]) == 3
    assert total_frames(do(small, "shorter 20%")[0]) <= .84 * 240
    assert do(small, "shorter 2")[0]["duration"] == pytest.approx(2, abs=.25)


def test_shorter_spares_the_shot_you_just_chose(small):
    plan, _ = do(small, "swap 3", "shorter 6.5")
    assert 3 in [s["ref_shot"] for s in plan["shots"]] and plan["duration"] <= 6.8


def test_ripple(small):
    plan, _ = do(small, "drop 2")
    assert total_frames(plan) == 216 and plan["texts"][0]["end_frame"] == 48 and plan["texts"][1]["start_frame"] == 74
    plan, _ = do(small, "length 7 1.5")
    assert plan["duration"] == pytest.approx(8.3)


def test_named_swap_exchange_and_style(small):
    plan, _ = do(small, "swap 2 clip=ridge at=1.5", "exchange 1 4", 'text t2 words="new words" color=yellow y=0.2 box=none', "transition 4 whip",
                 "grade 0.3", "sound clips", 'add-text words="the end" start=7 end=8')
    assert "phone_ridge" in plan["shots"][1]["clip"]["path"] and plan["shots"][1]["clip"]["in"] == 1.5
    assert plan["texts"][1]["text"] == "new words" and plan["texts"][1]["color"] == "yellow"
    assert plan["shots"][3]["transition_in"]["type"] == "whip" and plan["grade"]["strength"] == .3
    assert plan["texts"][-1]["id"] == "n1" and plan["output"]["audio"] == "clips"


@pytest.mark.parametrize("line", ["swap 9", "text t9 size=x2", "text t1 color=notacolour", "swap 1 clip=nothing", "swap 1 at=99", "shorter 60", "dance", "drop", "transition 1 whip",
                                  "length 1 40", 'text t1 words="unclosed'])
def test_bad_notes_explain_themselves(small, line):
    with pytest.raises(ToolError):
        do(small, line)


def test_repeated_swaps_keep_moving(small):
    plan = small.load(1)
    clips, seen = read_json(small.index)["clips"], []
    for _ in range(4):
        notes.apply(plan, clips, "swap 2")
        seen.append((plan["shots"][1]["clip"]["path"], plan["shots"][1]["clip"]["in"]))
    assert len(set(seen)) == 4


def test_project_names_cannot_escape():
    for name in ("../x", "a/b", "", ".hidden", "c:\\x"):
        with pytest.raises(ToolError):
            Project(name, create=True)


def test_the_whole_name_of_a_clip_wins_over_a_part_of_another():
    from rm_core import cli, notes
    clips = [{"name": "178.mp4"}, {"name": "78.mp4"}, {"name": "sea.mp4"}]
    assert notes.find_clip(clips, "78.mp4")["name"] == "78.mp4"
    assert notes.find_clip(clips, "SEA")["name"] == "sea.mp4"
    try:
        notes.find_clip(clips, "78")
    except cli.ToolError as e:
        assert "Several" in str(e)
    else:
        raise AssertionError("a part of two names has to be refused")
