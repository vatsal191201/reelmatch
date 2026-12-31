"""Edit operations behind plain-English notes. Each one changes a plan in place."""
import shlex

from . import cli, footage, media, text
from .plan import fps_of, refresh_times, resize_shot, total_frames, TRANSITIONS
from .text import FONTS

HELP = """swap N [clip=NAME] [at=SECONDS]   use another moment (the next best one, or the one named)
exchange A B                      trade the footage of two shots
drop N                            remove a shot
length N SECONDS                  make one shot longer or shorter
shorter SECONDS|PERCENT%          cut the whole edit down to SECONDS, or by PERCENT
text ID [words=".."] [size=x1.3] [x= y= color= box=COLOUR|none font=bold|medium|condensed|serif start= end= fade= outline=yes|no]
add-text words=".." start= end= [y=0.3] [size=0.045] ...
remove-text ID
title [words=".."] [subline=".."] [size=x1.2] [x= y= color= font=heavy|condensed|bold|grotesk|serif anchor=screen|scene behind=yes|no]
captions "your sentence"          words for captions that arrive one by one
effect ID|TYPE off|on             leave out one effect, or a kind: object_flash, letter_flash, silhouette, grid, negative, bw_to_colour, light_leak
transition N TYPE                 cut, dissolve, whip, flash, zoom, fade_black
zoom N FROM TO                    e.g. zoom 2 1.0 1.15
focus N X Y [CLOSER]              which part of a clip to keep, 0..1; moves in a little where the frame has no room
speed N FACTOR                    0.5 is half speed
grade STRENGTH [N]                colour match 0..1, for everything or one shot
sound none|clips"""


def number(words, what):
    try:
        return float(words)
    except ValueError:
        raise cli.ToolError(f"{what} should be a number, not {words!r}")


def pick_shot(plan, words):
    n = number(words, "Shot")
    n = int(n) if n == int(n) else 0
    if not 1 <= n <= len(plan["shots"]):
        raise cli.ToolError(f"There is no shot {n}", f"The edit has shots 1 to {len(plan['shots'])}.")
    return n - 1


def find_clip(clips, name):
    hits = [c for c in clips if name.lower() == c["name"].lower()] or [c for c in clips if name.lower() in c["name"].lower()]  # 78.mp4 is also a part of 178.mp4
    if len(hits) != 1:
        raise cli.ToolError(f"{'No clip' if not hits else 'Several clips'} matching {name!r}", "Clips: " + ", ".join(c["name"] for c in clips))
    return hits[0]


def swap(plan, clips, i, opts):
    if plan["kind"] == "talk":
        raise cli.ToolError("In a talking edit the shots are your sentences", "Run talk again with --keep to choose other lines.")
    shot = plan["shots"][i]
    old, seen = shot["clip"], shot.setdefault("rejected", [])
    pool = [find_clip(clips, opts["clip"])] if "clip" in opts else clips
    if "at" in opts:
        if "clip" not in opts:
            pool = [c for c in clips if c["path"] == old["path"]]
        clip, at = pool[0], number(opts["at"], "at")
        span = (shot["end_frame"] - shot["start_frame"]) / float(fps_of(plan))
        if at < 0 or at + span > clip["duration"] + .05:
            raise cli.ToolError(f"{clip['name']} is {clip['duration']:.1f}s long; {span:.1f}s from {at:.1f}s does not fit")
        choice = {"path": clip["path"], "in": at, "speed": 1.0, "score": None, "quality": None, "zoom_seen": 1.0, "face": False}
        near = footage.windows(clip, span)
        if near is not None:
            k = abs(near["start"] - at).argmin()
            choice.update(quality=round(float(near["quality"][k]), 3), zoom_seen=float(near["zoom"][k]), face=bool(near["face"][k] > .004),
                          fx=float(near["fx"][k]), fy=float(near["fy"][k]))
    else:
        seen.append({"path": old["path"], "in": old["in"]})
        found = footage.options(plan, pool, i, avoid=seen) or footage.options(plan, pool, i, avoid=seen, allow_reuse=True)
        if not found:
            raise cli.ToolError(f"No other moment fits shot {i + 1}", "Add more clips, or name one with clip= and at=.")
        # A swap should look different, so prefer another clip when one is nearly as good.
        choice = next((o for o in found if o["path"] != old["path"] and o["score"] > found[0]["score"] - .3), found[0])
    footage.place(shot, choice)
    return f"shot {i + 1} now uses {choice['path'].replace(chr(92), '/').split('/')[-1]} from {choice['in']:.2f}s"


def cheapest_drops(plan, least, most):
    """Set of middle shots to remove, totalling least..most frames, that costs the edit least.

    Losing a good shot costs its quality; losing one that holds a whole text costs far more,
    and so does losing one the user has chosen or adjusted themselves.
    """
    best = {0: (0.0, ())}  # frames removed -> (cost, shots), the usual knapsack table
    for i, s in enumerate(plan["shots"][1:-1], 1):
        silenced = any(t["start_frame"] >= s["start_frame"] and t["end_frame"] <= s["end_frame"] for t in plan["texts"])
        cost = .3 + ((s.get("clip") or {}).get("quality") or .5) + (3 if silenced else 0) + (3 if s.get("touched") else 0)
        length = s["end_frame"] - s["start_frame"]
        for gone, (c, picks) in list(best.items()):
            total = gone + length
            if total <= most and (total not in best or c + cost < best[total][0]):
                best[total] = (c + cost, picks + (i,))
    fits = [v for k, v in best.items() if k >= least]
    return min(fits)[1] if fits else max(best.items())[1][1]


def shorter(plan, words):
    if plan["kind"] == "talk":
        raise cli.ToolError("To shorten a talking edit, run talk again with a smaller --length")
    fps, now = float(fps_of(plan)), total_frames(plan)
    goal = now * (1 - number(words[:-1], "Percent") / 100) if words.endswith("%") else number(words, "Seconds") * fps
    if not fps * .5 <= goal < now:
        raise cli.ToolError(f"The edit is {now / fps:.1f}s; {goal / fps:.1f}s is not a shorter length that works")
    dropped, lost = [], []
    # Whole shots go first, so the ones that stay keep the reference's rhythm.
    for i in sorted(cheapest_drops(plan, now - goal * 1.04, now - goal * .9), reverse=True):
        dropped.insert(0, plan["shots"][i]["id"])
        lost += resize_shot(plan, i, 0)
    if total_frames(plan) > goal * 1.04:  # then trim what is left evenly
        k = goal / total_frames(plan)
        for i, s in enumerate(list(plan["shots"])):
            lost += resize_shot(plan, i, max(5, round((s["end_frame"] - s["start_frame"]) * k)))
    return f"{now / fps:.1f}s is now {total_frames(plan) / fps:.1f}s" + (f", dropped shots {dropped}" if dropped else ", every shot trimmed") \
        + (f", lost texts {lost}" if lost else "")


def style(plan, t, opts):
    fps, end = float(fps_of(plan)), total_frames(plan)
    for key, v in opts.items():
        if key == "words":
            t["text"] = v.replace("\\n", "\n")
        elif key == "size":
            size = t["size"] * number(v[1:], "size") if v.startswith("x") else number(v, "size")
            t["size"] = round(min(.25, max(.01, size)), 4)
        elif key in ("x", "y"):
            t[key] = min(1.0, max(0.0, number(v, key)))
        elif key in ("start", "end"):
            t[key + "_frame"] = min(end, max(0, round(number(v, key) * fps)))
        elif key in ("color", "box"):
            from PIL import ImageColor
            if key == "box" and v == "none":
                t["box"] = None
                continue
            try:
                ImageColor.getrgb(v)
            except ValueError:
                raise cli.ToolError(f"Unknown colour {v!r}", "Use a name like 'yellow' or a code like #ffcc00.")
            t[key] = v
        elif key == "font":
            if v not in FONTS:
                raise cli.ToolError(f"Unknown font {v!r}", f"Fonts: {', '.join(FONTS)}")
            t["font"] = v
        elif key == "fade":
            t["fade_frames"] = max(0, round(number(v, "fade") * fps))
        elif key in ("outline", "shadow"):
            t[key] = v.lower() in ("yes", "true", "1", "on")
        else:
            raise cli.ToolError(f"Text has no setting {key!r}")


def refocus(plan, shot, x, y, closer=None):
    """Aim a shot at a point of its clip. A wide clip in an upright frame uses its full height, so aiming higher or lower needs a closer crop."""
    c, out = shot["clip"], plan["output"]
    info = media.probe(c["path"])
    k = max(out["width"] / info["width"], out["height"] / info["height"])
    seen = out["width"] / (info["width"] * k), out["height"] / (info["height"] * k)  # share of the clip in view, across and down
    tight = max(1.0, closer or 1.0)
    if closer is None:
        for part, want in zip(seen, (x, y)):
            need = min(want, 1 - want) * 2  # the largest view that can be centred on the point
            if part > need and abs(want - .5) > .02:
                tight = max(tight, min(1.35, part / max(need, .01)))
    c.update(focus_x=x, focus_y=y, crop=round(tight, 3))
    return tight


def set_title(plan, opts):
    t = next((e for e in plan.get("effects", []) if e["type"] == "title"), None)
    if t is None:
        raise cli.ToolError("This edit has no title inside the scene", "Use add-text for words on top of the picture.")
    for key, v in opts.items():
        if key == "words":
            t["text"] = v
        elif key == "subline":
            if not t.get("subline"):
                raise cli.ToolError("The reference has no small line by its title")
            t["subline"]["text"] = v
        elif key == "size":
            t["size_x"] = round(min(3, max(.3, t.get("size_x", 1) * number(v[1:], "size") if v.startswith("x") else number(v, "size"))), 3)
        elif key in ("x", "y"):
            t["moved"] = {**(t.get("moved") or {"x": t["x"], "y": t["y"]}), key: min(1.0, max(0.0, number(v, key)))}
        elif key == "color":
            style(plan, {}, {"color": v})
            t.setdefault("asked", {k: t[k] for k in ("x", "y", "h", "color")})["color"] = v
            t.pop("made_for", None)
        elif key == "font":
            style(plan, {}, {"font": v})
            t["font"] = v
        elif key == "anchor" and v in ("screen", "scene"):
            t["anchor"] = {**t.get("anchor", {}), "to": v}
        elif key == "behind":
            t["behind"] = v.lower() in ("yes", "true", "1", "on")
        else:
            raise cli.ToolError(f"The title has no setting {key}={v}")


def apply(plan, clips, line):
    """Run one operation line; returns a sentence saying what changed."""
    try:
        op, *rest = shlex.split(line)
    except ValueError as e:
        raise cli.ToolError(f"Cannot read {line!r}: {e}")
    opts = dict(w.split("=", 1) for w in rest if "=" in w)
    args = [w for w in rest if "=" not in w]
    shots = plan["shots"]
    try:
        if op == "swap":
            said = swap(plan, clips, pick_shot(plan, args[0]), opts)
        elif op == "exchange":
            a, b = pick_shot(plan, args[0]), pick_shot(plan, args[1])
            shots[a]["clip"], shots[b]["clip"] = shots[b]["clip"], shots[a]["clip"]
            for k in (a, b):  # the longer slot may need more footage than the moment had
                c = shots[k]["clip"]
                full = next((x["duration"] for x in clips if x["path"] == c["path"]), None)
                need = (shots[k]["end_frame"] - shots[k]["start_frame"]) / float(fps_of(plan)) * c["speed"]
                if full:
                    c["in"] = round(max(0.0, min(c["in"], full - need)), 4)
            said = f"shots {a + 1} and {b + 1} traded footage"
        elif op == "drop":
            i = pick_shot(plan, args[0])
            lost = resize_shot(plan, i, 0)
            said = f"removed shot {i + 1}" + (f" and texts {lost}" if lost else "")
        elif op == "length":
            i, frames = pick_shot(plan, args[0]), round(number(args[1], "Seconds") * float(fps_of(plan)))
            if frames < 3:
                raise cli.ToolError("A shot needs at least 3 frames", "Use drop to remove it.")
            c = shots[i]["clip"]
            full = next((x["duration"] for x in clips if x["path"] == c["path"]), None)
            need = frames / float(fps_of(plan)) * c["speed"]
            if full and need > full:
                raise cli.ToolError(f"That clip is only {full:.1f}s long", "Swap in a longer clip first.")
            if full:
                c["in"] = round(max(0.0, min(c["in"], full - need)), 4)
            resize_shot(plan, i, frames)
            said = f"shot {i + 1} is now {frames / float(fps_of(plan)):.2f}s"
        elif op == "shorter":
            said = shorter(plan, args[0])
        elif op in ("text", "remove-text"):
            t = next((t for t in plan["texts"] if t["id"] == args[0]), None)
            if t is None:
                raise cli.ToolError(f"There is no text {args[0]!r}", f"Texts: {[t['id'] for t in plan['texts']]}")
            if op == "text":
                before, out = t["size"], plan["output"]
                style(plan, t, opts)
                said = f"text {t['id']}: " + ", ".join(opts)
                if t["size"] > before and t["text"].strip():
                    fits = text.keep_lines(t, before, out["width"], out["height"])
                    if fits < t["size"]:
                        said += f" (only {fits / before:.2f}x: any bigger and the words would break onto another line; shorten them or use \\n to go bigger)"
                        t["size"] = fits
            else:
                plan["texts"].remove(t)
                said = f"removed text {t['id']}"
        elif op == "title":
            set_title(plan, opts)
            said = "title: " + ", ".join(opts)
        elif op == "captions":
            e = next((e for e in plan.get("effects", []) if e["type"] == "word_captions"), None)
            if e is None:
                raise cli.ToolError("This edit has no word-by-word captions")
            words = " ".join(args).split()
            for k, slot in enumerate(e["words"]):
                slot["text"] = words[k] if k < len(words) else ""
            said = f"captions: {min(len(words), len(e['words']))} of {len(words)} words fit"
        elif op == "effect":
            hit = [e for e in plan.get("effects", []) if args[0] in (e["id"], e["type"])]
            if not hit or args[1] not in ("on", "off"):
                raise cli.ToolError(f"No effect {args[0]!r}" if not hit else "Say on or off", "Effects: " + ", ".join(f"{e['id']} ({e['type']})" for e in plan.get("effects", [])))
            for e in hit:
                e["off"] = args[1] == "off"
            said = f"{args[0]} {args[1]}"
        elif op == "add-text":
            if not {"words", "start", "end"} <= set(opts):
                raise cli.ToolError("add-text needs words=, start= and end=")
            taken = {t["id"] for t in plan["texts"]}
            tid = next(f"n{k}" for k in range(1, 999) if f"n{k}" not in taken)
            t = {"id": tid, "text": "", "start_frame": 0, "end_frame": 1, "x": .5, "y": .3, "size": .045, "font": "bold", "align": "center",
                 "color": "#ffffff", "box": None, "outline": False, "shadow": True, "fade_frames": 0}
            style(plan, t, opts)
            plan["texts"].append(t)
            said = f"added text {tid}"
        elif op == "transition":
            i = pick_shot(plan, args[0])
            if args[1] not in TRANSITIONS or i == 0:
                raise cli.ToolError("Transitions go into shots 2 onward", f"Types: {', '.join(sorted(TRANSITIONS))}")
            shots[i]["transition_in"] = {"type": args[1], "frames": 0 if args[1] == "cut" else max(4, round(float(fps_of(plan)) * .3))}
            said = f"shot {i + 1} now comes in with {args[1]}"
        elif op == "zoom":
            i = pick_shot(plan, args[0])
            shots[i]["clip"]["zoom"] = [min(2.0, max(1.0, number(v, "zoom"))) for v in args[1:3]]
            said = f"shot {i + 1} zooms {args[1]} to {args[2]}"
        elif op == "focus":
            i = pick_shot(plan, args[0])
            tight = refocus(plan, shots[i], min(1, max(0, number(args[1], "x"))), min(1, max(0, number(args[2], "y"))), number(args[3], "closer") if len(args) > 3 else None)
            said = f"shot {i + 1} reframed" + (f", {tight:.2f}x closer to make room" if tight > 1 else "")
        elif op == "speed":
            i = pick_shot(plan, args[0])
            v = number(args[1], "speed")
            if not .25 <= v <= 4:
                raise cli.ToolError("Speed must be between 0.25 and 4")
            shots[i]["clip"]["speed"] = v
            said = f"shot {i + 1} plays at {v}x"
        elif op == "grade":
            v = min(1.0, max(0.0, number(args[0], "strength")))
            if len(args) > 1:
                shots[pick_shot(plan, args[1])]["clip"]["grade_strength"] = v
            else:
                plan.setdefault("grade", {})["strength"] = v
            said = f"colour match strength {v}"
        elif op == "sound":
            if args[0] not in ("none", "clips"):
                raise cli.ToolError("sound is none or clips")
            plan["output"]["audio"] = args[0]
            said = f"sound: {args[0]}"
        else:
            raise cli.ToolError(f"Unknown operation {op!r}", HELP)
    except IndexError:
        raise cli.ToolError(f"{line!r} is missing something", HELP)
    if op in ("swap", "exchange", "length", "zoom", "focus", "speed", "transition"):
        for w in args[:2 if op == "exchange" else 1]:
            plan["shots"][pick_shot(plan, w)]["touched"] = True
    refresh_times(plan)
    return said
