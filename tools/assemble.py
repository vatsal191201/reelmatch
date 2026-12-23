#!/usr/bin/env python3
"""Fill the reference's pattern with the user's best moments and render it."""
import copy

from rm_core import audio, cli, footage, render
from rm_core.plan import Project, fps_of, load_plan, read_json, refresh_times


def snap_cuts(plan, tolerance):
    """Pull cuts onto the beat, never further than `tolerance` frames from the reference."""
    beat, fps = plan.get("beat") or {}, float(fps_of(plan))
    if beat.get("confidence", 0) < .3:
        return 0
    moved = 0
    for left, right in zip(plan["shots"], plan["shots"][1:]):
        f = audio.snap(left["end_frame"], beat["beats"], fps, tolerance)
        if f != left["end_frame"] and left["start_frame"] + 1 < f < right["end_frame"] - 1:
            left["end_frame"] = right["start_frame"] = f
            moved += 1
    return moved


def build(pattern, index, words=None, snap=1, grade=.7, sound="none"):
    """Pattern + footage -> a filled plan. Returns (plan, warnings)."""
    plan = copy.deepcopy(pattern)
    plan["kind"] = "edit"
    plan["output"]["audio"] = sound
    plan["grade"] = {"target": plan["look"], "strength": grade}
    snap_cuts(plan, snap)
    for t in plan["texts"]:
        if t["id"] in (words or {}):
            t["text"] = words.pop(t["id"]).replace("\\n", "\n")
    if words:
        raise cli.ToolError(f"No text called {', '.join(words)} in the pattern", f"Texts: {[t['id'] for t in plan['texts']]}")
    warnings = footage.fill(plan, index["clips"])
    for t in plan["texts"]:
        if t["text"].strip() and t["text"].split() == t.get("reference_text", "").split():
            warnings.append(f"Text {t['id']} uses the reference's exact words. Use the user's own.")
    return refresh_times(plan), warnings


def summary(plan):
    return [{"shot": s["id"], "start": s["start"], "end": s["end"], "clip": s["clip"]["path"].replace("\\", "/").split("/")[-1],
             "from": round(s["clip"]["in"], 2), "quality": s["clip"].get("quality"), "in": s["transition_in"]["type"]} for s in plan["shots"]]


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("--project", required=True)
    ap.add_argument("--text", action="append", default=[], metavar="ID=WORDS", help="words for a text slot, e.g. t1='My morning'")
    ap.add_argument("--audio", choices=["none", "clips"], default="none", help="keep the clips' own sound (music is never added)")
    ap.add_argument("--snap-frames", type=int, default=1, help="how far a cut may move to land on the beat")
    ap.add_argument("--grade", type=float, default=.7, help="colour match strength, 0 to 1")
    ap.add_argument("--plan", help="render this hand-edited plan as a new version instead of building one")
    ap.add_argument("--draft", action="store_true", help="faster, rougher encode")
    a = ap.parse_args()
    project = Project(a.project)
    if a.plan:
        plan, warnings = refresh_times(load_plan(a.plan)), []
        note = "hand-edited plan"
    else:
        words = {}
        for item in a.text:
            key, eq, value = item.partition("=")
            if not eq:
                raise cli.ToolError(f"--text {item!r} should look like t1='Your words'")
            words[key.strip()] = value
        plan, warnings = build(load_plan(project.pattern), read_json(project.index), words, a.snap_frames, a.grade, a.audio)
        note = "first match" if not project.versions() else "new match"
    n, _, plan = project.save_version(plan, note)
    cli.log(f"Rendering version {n}...")
    video, more = render.render_version(project, n, plan, a.draft)
    return {"project": project.name, "version": n, "video": video, "duration": plan["duration"], "audio": plan["output"]["audio"],
            "shots": summary(plan), "warnings": warnings + more,
            "needs_words": [{k: t.get(k) for k in ("id", "reference_text", "duration", "start", "end")} for t in plan["texts"] if not t["text"].strip()],
            "next": "Run check before showing this to the user."}


if __name__ == "__main__":
    cli.main(run)
