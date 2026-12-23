"""Talking-head logic on word lists, plus one real pass through speech recognition."""
from difflib import SequenceMatcher

import pytest
from conftest import tool

from rm_core import media, speech


def words(*lines, gap=.8):
    out, t = [], 0.0
    for line in lines:
        for w in line.split():
            out.append({"i": len(out), "file": "a.mp4", "text": w, "start": round(t, 3), "end": round(t + .25, 3), "p": .95})
            t += .28
        t += gap
    return out


def kept(*lines):
    return [l["text"] for l in speech.judge(speech.to_lines(words(*lines))) if l["keep"]]


def test_abandoned_start_and_retake():
    assert kept("The first thing you need", "Sorry let me start again.", "The first thing you need is a plan.", "Then you do it.") \
        == ["The first thing you need is a plan.", "Then you do it."]


def test_last_equal_take_wins():
    lines = speech.judge(speech.to_lines(words("We tested nine cheap microphones.", "We tested nine cheap microphones.")))
    assert [l["keep"] for l in lines] == [False, True] and "take of line 2" in lines[0]["reason"]


def test_fillers_and_stutters_go_but_emphasis_stays():
    assert kept("Um so I want I want to, uh, show you this.") == ["so I want to, show you this."]
    assert kept("It is very very good.") == ["It is very very good."]


def test_similar_but_different_points_both_stay():
    assert len(kept("First, write a list of tasks.", "Second, book time before lunch.", "Third, stop working at six.")) == 3


def test_misheard_retake_is_still_a_retake():
    assert kept("Second, I boop the hard work first.", "Second, I book the hard work first.") == ["Second, I book the hard work first."]


def test_removed_word_splits_the_shot():
    line = speech.judge(speech.to_lines(words("I will um show you")))[0]
    assert [[w["text"] for w in s] for s in speech.spans(line)] == [["I", "will"], ["show", "you"]]


def test_length_target_keeps_ends():
    lines = speech.judge(speech.to_lines(words(*[f"Point {n} covers topic{n} in some depth today." for n in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")])))
    full = sum(speech.seconds(l) for l in lines)
    speech.fit(lines, full / 2)
    now = [l for l in lines if l["keep"]]
    assert sum(map(speech.seconds, now)) <= full / 2 * 1.06 and lines[0]["keep"] and lines[-1]["keep"]


real = pytest.mark.xdist_group("speech")


@pytest.fixture(scope="session")
def spoken(tmp_path_factory):
    if b" flite " not in media.run(["ffmpeg", "-hide_banner", "-filters"]):
        pytest.skip("this ffmpeg has no flite speech synthesiser")
    import make_talk
    d = tmp_path_factory.mktemp("talk")
    make_talk.make(d / "talking.mp4")
    r = tool("talk", d / "talking.mp4", "--project", "t", "--length", 15, "--captions", "--model", "tiny", "--language", "en", "--draft", projects=d)
    return d, r


@real
def test_real_speech_end_to_end(spoken):
    d, r = spoken
    said = {l["text"]: l for l in r["lines"]}
    redo = next(l for t, l in said.items() if "start again" in t.lower())
    first = [l for t, l in said.items() if t.lower().startswith("first")]
    assert not redo["keep"] and [l["keep"] for l in first] == [False, True]  # the abandoned start goes, the full take stays
    assert r["duration"] == pytest.approx(15, rel=.15)
    info = media.probe(r["video"])
    assert (info["width"], info["height"], info["has_audio"]) == (1080, 1920, True)


@real
def test_spoken_result_says_only_kept_lines(spoken):
    """Listen to the finished video again: cut lines are gone, kept ones are intact."""
    d, r = spoken
    again = tool("talk", r["video"], "--project", "t2", "--list", "--model", "tiny", "--language", "en", projects=d)
    heard = " ".join(l["text"] for l in again["lines"]).lower()
    said = " ".join(l["text"] for l in r["lines"] if l["keep"]).lower()
    # The small test model mishears a word here and there ("tasks"/"tests"), so compare likeness, not spelling.
    alike = lambda a, b: SequenceMatcher(None, a, b, autojunk=False).ratio()
    assert "start again" not in heard and "sorry" not in heard
    assert alike(said, heard) > .85, (said, heard)
    everything = " ".join(l["text"] for l in r["lines"]).lower()
    assert alike(said, heard) > alike(everything, heard) + .05  # and it is closer to the edit than to the raw recording


@real
def test_choose_lines(spoken):
    d, r = spoken
    picks = [l["line"] for l in r["lines"] if l["text"].lower().startswith(("three", "third"))]
    out = tool("talk", d / "talking.mp4", "--project", "t", "--keep", ",".join(map(str, picks)), "--list", "--model", "tiny", "--language", "en", projects=d)
    assert [l["line"] for l in out["lines"] if l["keep"]] == picks
