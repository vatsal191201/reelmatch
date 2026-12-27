#!/usr/bin/env python3
"""Fill the reference's pattern with the user's best moments and render it."""
import copy
import tempfile

from rm_core import audio, cli, footage, layer_notes, layers, media, render, stage, vision
from rm_core.plan import Project, fps_of, layered, load_plan, read_json, refresh_times, validate


def snap_cuts(plan, tolerance):
    """Pull cuts onto the beat, never further than `tolerance` frames from the reference.

    Only where the reference itself cuts on the beat, and never next to a flicker of a shot: moving one end of a
    three-frame shot by a frame changes its rhythm by a third.
    """
    beat, fps = plan.get("beat") or {}, float(fps_of(plan))
    if beat.get("confidence", 0) < .3 or (beat.get("cuts_on_beat") or 0) < .6:
        return 0
    moved = 0
    for left, right in zip(plan["shots"], plan["shots"][1:]):
        f = audio.snap(left["end_frame"], beat["beats"], fps, tolerance)
        if min(left["end_frame"] - left["start_frame"], right["end_frame"] - right["start_frame"]) < 8:
            continue
        if f != left["end_frame"] and left["start_frame"] + 1 < f < right["end_frame"] - 1:
            for e in plan.get("effects", []):  # what starts or stops with the cut moves with it
                for end in ("start_frame", "end_frame"):
                    if e[end] == left["end_frame"]:
                        e[end] = f
            left["end_frame"] = right["start_frame"] = f
            moved += 1
    return moved


def upright(plan, width=1080, height=1920):
    """Turn the output into a vertical one; words keep their size against the picture's width."""
    out = plan["output"]
    k = out["height"] / out["width"] * width / height
    for t in plan["texts"]:
        t["size"] = round(t["size"] * k, 4)
    for e in plan.get("effects", []):
        if e["type"] == "title":
            e["h"] = round(e["h"] * k * 1.25, 4)
            if e.get("subline"):
                e["subline"]["size"] = round(e["subline"]["size"] * k, 4)
        for w in e.get("words", []):
            w["size"] = round(w["size"] * k * 1.3, 4)
    out.update(width=width, height=height)


def put_words(plan, words, title=None, subline=None, captions=None):
    """The user's words into the slots the reference has."""
    warnings = []
    words = dict(words or {})
    effects = {e["type"]: e for e in plan.get("effects", [])}
    for t in plan["texts"]:
        if t["id"] in words:
            t["text"] = words.pop(t["id"]).replace("\\n", "\n")
    title = words.pop("title", title)
    if words:
        raise cli.ToolError(f"No text called {', '.join(words)} in the pattern", f"Texts: {[t['id'] for t in plan['texts']]}")
    for name, given in (("title", title), ("subline", subline), ("word_captions", captions)):
        if given and (name not in effects if name != "subline" else not (effects.get("title") or {}).get("subline")):
            raise cli.ToolError(f"The reference has no {name.replace('_', ' ')}", "Leave it out, or use --text for its other words.")
    if title:
        effects["title"]["text"] = title
    if subline:
        effects["title"]["subline"]["text"] = subline
    if captions:
        slots, given = effects["word_captions"]["words"], captions.split()
        for slot, word in zip(slots, given):
            slot["text"] = word
        if len(given) != len(slots):
            warnings.append(f"The reference shows {len(slots)} caption words, one at a time; you gave {len(given)}." + (" The extra ones were left out." if len(given) > len(slots) else ""))
    said = [(t["text"], t.get("reference_text", ""), t["id"]) for t in plan["texts"]]
    if "title" in effects:
        said.append((effects["title"]["text"], effects["title"]["reference_text"], "title"))
    warnings += [f"Text {name} uses the reference's exact words. Use the user's own." for ours, theirs, name in said if ours.strip() and ours.lower().split() == theirs.lower().split()]
    return warnings


def build(pattern, index, words=None, snap=1, grade=.7, sound="none", vertical=False, topic=None, workdir=None, **said):
    """Pattern + footage -> a filled plan. Returns (plan, warnings). With a `workdir`, likely shots for effects are looked at closely."""
    plan = copy.deepcopy(pattern)
    plan["kind"] = "edit"
    plan["output"]["audio"] = sound
    plan["grade"] = {"target": plan["look"], "strength": grade}
    if vertical:
        upright(plan)
    snap_cuts(plan, snap)
    warnings = put_words(plan, words, **said)
    close = stage.judge(plan, workdir) if workdir and plan.get("effects") else None
    warnings += footage.fill(plan, index["clips"], topic, close)
    vision.release()
    return refresh_times(plan), warnings


def build_layers(recipe, index, words, grade=.7, topic=None, shape=None):
    """Recipe + footage -> a filled recipe. Returns (plan, warnings)."""
    plan = copy.deepcopy(recipe)
    plan["kind"] = "edit"
    plan.setdefault("grade", {})["strength"] = grade
    warnings = []
    for key, said in words.items():
        if key not in plan["words"]:
            raise cli.ToolError(f"No text called {key} in the recipe", f"Texts: {list(plan['words'])}")
        plan["words"][key]["text"] = said.replace("\\n", "\n")
        if said.strip() and said.lower().split() == (plan["words"][key].get("reference") or "").lower().split():
            warnings.append(f"Text {key} uses the reference's exact words. Use the user's own.")
    if shape:
        layers.reshape(plan, *shape)
    warnings += layers.fill(plan, index["clips"], topic)
    vision.release()
    validate(plan)
    return refresh_times(plan), warnings


def finish_layers(project, plan, warnings, note, draft):
    n, _, plan = project.save_version(plan, note)
    cli.log(f"Rendering version {n}...")
    video, more = render.render_version(project, n, plan, draft)
    return {"project": project.name, "version": n, "video": video, "duration": plan["duration"], "audio": plan["output"]["audio"], "subject": plan.get("subject"),
            "size": f"{plan['output']['width']}x{plan['output']['height']}", "made_of_layers": True, "places": layers.summary(plan), "account": layers.account(plan), "warnings": warnings + more,
            "needs_words": [{"id": k, "reference_text": w.get("reference"), "about": w.get("about")} for k, w in plan["words"].items() if not (w.get("text") or "").strip()],
            "next": "Run check before showing this to the user."}


def summary(plan):
    return [{"shot": s["id"], "start": s["start"], "end": s["end"], "clip": s["clip"]["path"].replace("\\", "/").split("/")[-1],
             "from": round(s["clip"]["in"], 2), "quality": s["clip"].get("quality"), "in": s["transition_in"]["type"]} for s in plan["shots"]]


def effect_summary(plan):
    """What each kind of effect came to: how many the reference has and how many are in ours."""
    out = {}
    for e in plan.get("effects", []):
        row = out.setdefault(e["type"], {"in_reference": 0, "made": 0})
        row["in_reference"] += 1
        done = {"title": e.get("text", "").strip(), "letter_flash": True, "object_flash": e.get("targets"), "silhouette": e.get("on"),
                "word_captions": any(w["text"].strip() for w in e.get("words", [])), "grid": any(t.get("clip") for t in e.get("tiles", []))}.get(e["type"], True)
        row["made"] += bool(done)
    flashed = sorted({t["label"] for e in plan.get("effects", []) for t in e.get("targets") or []})
    return {**out, **({"flashed": flashed} if flashed else {})}


def sound_of(project, given, under=0):
    if not given:
        return {}
    if given == "reference":
        ref = read_json(project.pattern)["reference"].get("path") if project.pattern.exists() else None
        if not ref:
            raise cli.ToolError("The reference's own file is not on this computer any more", "Give the sound as a file.")
        given = ref
    return {"file": given, "under": str(under)}


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("--project", required=True)
    ap.add_argument("--text", action="append", default=[], metavar="ID=WORDS", help="words for a text slot, e.g. t1='My morning'")
    ap.add_argument("--title", help="your word or two for the big title inside the scene")
    ap.add_argument("--subline", help="your words for the small handwritten line by the title")
    ap.add_argument("--captions", help="your sentence for captions that arrive word by word")
    ap.add_argument("--subject", help="what the reel is about, e.g. 'our beach holiday'; without it, whatever most clips show")
    ap.add_argument("--vertical", action="store_true", help="make it 1080x1920 instead of the reference's own shape")
    ap.add_argument("--shape", metavar="WxH", help="any other output size, e.g. 1920x1080 (edits made of layers only)")
    ap.add_argument("--audio", choices=["none", "clips"], default="none", help="keep the clips' own sound (music is only added with --sound)")
    ap.add_argument("--sound", metavar="FILE", help="only if the user asks: put this file's sound on the edit ('reference' for the reference's own)")
    ap.add_argument("--under", type=float, default=0, help="with --sound: how loud the clips' own sound stays underneath, 0 to 1")
    ap.add_argument("--shots", action="store_true", help="use the pattern of shots even when the reference was read as layers")
    ap.add_argument("--snap-frames", type=int, default=1, help="how far a cut may move to land on the beat")
    ap.add_argument("--grade", type=float, default=.7, help="colour match strength, 0 to 1")
    ap.add_argument("--plan", help="render this hand-edited plan as a new version instead of building one")
    ap.add_argument("--draft", action="store_true", help="faster, rougher encode")
    a = ap.parse_args()
    project = Project(a.project)
    words = {}
    for item in a.text:
        key, eq, value = item.partition("=")
        if not eq:
            raise cli.ToolError(f"--text {item!r} should look like t1='Your words'")
        words[key.strip()] = value
    if a.plan and layered(plan := load_plan(a.plan)):
        return finish_layers(project, refresh_times(plan), [], "hand-edited plan", a.draft)
    recipe = read_json(project.recipe) if project.recipe.exists() and not a.shots and not a.plan else {}
    if recipe.get("use"):
        validate(recipe)
        if a.title or a.subline or a.captions:
            raise cli.ToolError("This edit is made of layers, so every text has an id", f"Use --text for {list(recipe['words'])}.")
        shape = (1080, 1920) if a.vertical else None
        if a.shape:
            try:
                w, h = (int(v) for v in a.shape.lower().split("x"))
                shape = media.even(w), media.even(h)
            except ValueError:
                raise cli.ToolError(f"--shape {a.shape!r} should look like 1080x1920")
        cli.log("Choosing your shots...")
        plan, warnings = build_layers(recipe, read_json(project.index), words, a.grade, a.subject, shape)
        layer_notes.sound(plan, "track" if a.sound else a.audio, sound_of(project, a.sound, a.under))
        return finish_layers(project, plan, warnings, "first match" if not project.versions() else "new match", a.draft)
    if a.sound or a.shape:
        raise cli.ToolError("--sound and --shape work for edits made of layers", "This reference was read as ordinary shots; leave them out, or make its recipe with recipe.py.")
    if a.plan:
        plan, warnings = refresh_times(plan), []
        note = "hand-edited plan"
    else:
        cli.log("Choosing your shots...")
        with tempfile.TemporaryDirectory(prefix="reelmatch-") as work:
            plan, warnings = build(load_plan(project.pattern), read_json(project.index), words, a.snap_frames, a.grade, a.audio, a.vertical, a.subject, work,
                                   title=a.title, subline=a.subline, captions=a.captions)
        note = "first match" if not project.versions() else "new match"
    n, _, plan = project.save_version(plan, note)
    cli.log(f"Rendering version {n}...")
    video, more = render.render_version(project, n, plan, a.draft)
    return {"project": project.name, "version": n, "video": video, "duration": plan["duration"], "audio": plan["output"]["audio"],
            "subject": plan.get("subject"), "size": f"{plan['output']['width']}x{plan['output']['height']}",
            "shots": summary(plan), "effects": effect_summary(plan), "warnings": warnings + more,
            "needs_words": [{k: t.get(k) for k in ("id", "reference_text", "duration", "start", "end")} for t in plan["texts"] if not t["text"].strip()],
            "next": "Run check before showing this to the user."}


if __name__ == "__main__":
    cli.main(run)
