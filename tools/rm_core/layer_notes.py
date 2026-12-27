"""Changes to an edit made of layers, behind plain-English notes. The counterpart of notes.py."""
import shlex

from . import cli, layers, scene
from .notes import find_clip, number
from .plan import fps_of
from .text import FONTS

HELP = """for an edit made of layers (places are s1, s2, ... as assemble and check name them):
swap s12 [clip=NAME] [at=SECONDS] another moment for one place (the next best one, or the one named)
exchange s3 s9                    trade the footage of two places
focus s12 X Y [CLOSER]            which part of the clip to keep, 0..1
speed s12 FACTOR                  0.5 is half speed
mute s12 [off]                    leave this clip's sound out
text ID words=".." [size=x1.2] [color= font= x= y=]
hide LAYER / show LAYER           leave out one layer by its id (a line, a filled shape, words)
grade STRENGTH [s12]              colour match 0..1, for everything or one place
lift s12 AMOUNT                   brighter (0.3) or darker (-0.3), in stops
cut FROM TO                       take a stretch out of the finished edit, in seconds
sound none|clips|track [file=PATH] [from=SECONDS] [under=0..1]"""


def place(plan, name):
    name = name if str(name).startswith("s") else f"s{name}"
    if name not in plan["slots"]:
        raise cli.ToolError(f"There is no place {name}", f"The edit has places s1 to s{len(plan['slots'])}.")
    return name


def layer(plan, name):
    hit = [n for n, _ in scene.walk(plan) if n.get("id") == name]
    if not hit:
        raise cli.ToolError(f"There is no layer {name!r}", "Layers with a name: " + ", ".join(sorted({n["id"] for n, _ in scene.walk(plan) if n.get("id")})[:40]))
    return hit


def swap(plan, clips, name, opts):
    slot = plan["slots"][name]
    name = slot["same_as"] if slot.get("same_as") in plan["slots"] else name
    slot = plan["slots"][name]
    old = slot.pop("clip", None)
    pool = [find_clip(clips, opts["clip"])] if "clip" in opts else clips
    if "at" in opts:
        clip = pool[0] if "clip" in opts else next((c for c in clips if old and c["path"] == old["path"]), None)
        if clip is None:
            raise cli.ToolError("Say which clip with clip=")
        at = number(opts["at"], "at")
        if not 0 <= at < clip["duration"]:
            raise cli.ToolError(f"{clip['name']} is {clip['duration']:.1f}s long")
        q = layers.asked(plan)[name]
        span = (max(q["at"]) - min(q["at"])) / float(fps_of(plan))
        shape = max(q["shapes"])
        look = layers.spot(clip, at + span / 2) or {"people": 0}
        o = {"path": clip["path"], "in": at, "speed": 1.0 if at + span <= clip["duration"] + .1 else max(.4, (clip["duration"] - at) / span), "quality": None, "face": bool(look["people"]), "fx": look.get("px", .5), "fy": look.get("py", .5)}
        layers.put(slot, {}, clip, o, layers.frame_up(slot, shape, (q["size"] * shape, q["size"]), clip, o, span), layers.footage.understand([clip]), span)
    else:
        if old:
            slot.setdefault("rejected", []).append({"path": old["path"], "in": old["in"]})
        layers.fill(plan, pool, plan.get("subject"), only={name})
    for s in plan["slots"].values():
        if s.get("same_as") == name:
            s["clip"] = dict(slot["clip"])
    c = slot["clip"]
    return f"{name} now uses {c['path'].replace(chr(92), '/').split('/')[-1]} from {c['in']:.2f}s"


def apply(plan, clips, line):
    try:
        op, *args = shlex.split(line)
    except ValueError as e:
        raise cli.ToolError(f"Could not read {line!r}: {e}")
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    args = [a for a in args if "=" not in a]

    def need(k):
        if len(args) < k:
            raise cli.ToolError(f"{op!r} needs more after it", HELP)
    if op == "swap":
        need(1)
        return swap(plan, clips, place(plan, args[0]), opts)
    if op == "exchange":
        need(2)
        a, b = (plan["slots"][place(plan, x)] for x in args[:2])
        a["clip"], b["clip"] = b["clip"], a["clip"]
        return f"{args[0]} and {args[1]} traded footage"
    if op == "focus":
        need(3)
        c = plan["slots"][place(plan, args[0])]["clip"]
        c["focus_x"], c["focus_y"] = (min(1.0, max(0.0, number(v, "Focus"))) for v in args[1:3])
        if len(args) > 3:
            c["crop"] = min(3.0, max(1.0, number(args[3], "Closer")))
        return f"{args[0]} reframed"
    if op == "speed":
        need(2)
        plan["slots"][place(plan, args[0])]["clip"]["speed"] = min(8.0, max(.1, number(args[1], "Speed")))
        return f"{args[0]} plays at {args[1]}x"
    if op == "mute":
        need(1)
        plan["slots"][place(plan, args[0])]["mute"] = args[1:] != ["off"]
        return f"{args[0]} is {'heard again' if args[1:] == ['off'] else 'silent'}"
    if op == "text":
        need(1)
        if args[0] not in plan["words"]:
            raise cli.ToolError(f"There is no text {args[0]!r}", f"Texts: {', '.join(plan['words'])}")
        nodes = [n for n, _ in scene.walk(plan) if n["kind"] == "text" and n["words"] == args[0]]
        for k, v in opts.items():
            if k == "words":
                plan["words"][args[0]]["text"] = v.replace("\\n", "\n")
            elif k == "size":
                for n in nodes:
                    if scene.moving(n.get("size")):
                        raise cli.ToolError("This text changes size over time; edit its layer in the plan instead")
                    n["size"] = round(n.get("size", .05) * number(v[1:], "size"), 4) if v.startswith("x") else number(v, "size")
            elif k in ("color", "font"):
                if k == "font" and v not in FONTS:
                    raise cli.ToolError(f"Unknown font {v!r}", f"Fonts: {', '.join(FONTS)}")
                for n in nodes:
                    n[k] = v
            elif k in ("x", "y"):
                for n in nodes:
                    box = list(scene.at(n.get("box"), 0, (0, 0, 1, 1)))
                    i = "xy".index(k)
                    box[i] = round(number(v, k) - box[i + 2] / 2, 4)
                    n["box"] = box
            else:
                raise cli.ToolError(f"Text has no setting {k!r}")
        return f"text {args[0]} changed"
    if op in ("hide", "show"):
        need(1)
        for n in layer(plan, args[0]):
            if op == "hide":
                n.setdefault("note", "")
                n["opacity"] = 0
            else:
                n.pop("opacity", None)
        return f"{args[0]} is {'left out' if op == 'hide' else 'back'}"
    if op == "grade":
        need(1)
        k = min(1.0, max(0.0, number(args[0], "Strength")))
        if len(args) > 1:
            plan["slots"][place(plan, args[1])]["clip"]["grade_strength"] = k
        else:
            plan.setdefault("grade", {})["strength"] = k
        return f"colour match {k:g}" + (f" for {args[1]}" if len(args) > 1 else "")
    if op == "lift":
        need(2)
        plan["slots"][place(plan, args[0])]["clip"]["lift"] = min(1.5, max(-1.5, number(args[1], "Lift")))
        return f"{args[0]} is {'brighter' if number(args[1], 'Lift') > 0 else 'darker'}"
    if op == "cut":
        need(2)
        fps = float(fps_of(plan))
        a, b = (round(number(v, "Time") * fps) for v in args[:2])
        if not 0 <= a < b <= plan["frames"] or b - a >= plan["frames"]:
            raise cli.ToolError(f"The edit runs from 0 to {plan['frames'] / fps:.2f}s")
        keep = [[0, 0], [a, b, "hold"]] if a else [[0, b]]
        left = plan["frames"] - (b - a)
        if a > 1:
            keep = [[0, 0], [a - 1, a - 1], [a, b, "hold"]]
        if left > a + 1:
            keep.append([left - 1, plan["frames"] - 1])
        plan["scene"] = [{"kind": "group", "time": {"keys": keep}, "children": plan["scene"]}]
        plan["frames"] = left
        return f"took out {(b - a) / fps:.2f}s; the edit is now {left / fps:.2f}s"
    if op == "sound":
        need(1)
        sound(plan, args[0], opts)
        return f"sound: {args[0]}"
    raise cli.ToolError(f"Unknown change {op!r}", HELP)


def sound(plan, kind, opts):
    from pathlib import Path
    if kind not in ("none", "clips", "track"):
        raise cli.ToolError("Sound is none, clips or track")
    plan["output"]["audio"] = kind
    if kind != "track":
        plan["output"].pop("track", None)
        return
    old = plan["output"].get("track") or {}
    path = opts.get("file") or old.get("path")
    if not path or not Path(path).expanduser().exists():
        raise cli.ToolError("Which sound file?", "Add file=PATH, a song or a video whose sound to use.")
    from . import media
    if media.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", Path(path).expanduser()]).strip() == b"":
        raise cli.ToolError("That file has no sound in it")
    plan["output"]["track"] = {"path": str(Path(path).expanduser().resolve()), "from": number(opts["from"], "from") if "from" in opts else old.get("from", 0)}
    if "under" in opts:
        plan["output"]["under"] = min(1.0, max(0.0, number(opts["under"], "under")))
