#!/usr/bin/env python3
"""Read a reference reel and write its edit pattern (cuts, beats, text, motion, look)."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from rm_core import audio, captions, cli, color, detect, effects, media, text, vision
from rm_core.plan import Project, load_plan, refresh_times, renumber, write_json


def make_shots(sig, marks, texts):
    """Shots between the marks, each with its camera move and look."""
    n = sig["frames"]
    h, w = sig["greys"].shape[1:]
    edges = [0] + [m["frame"] for m in marks] + [n]
    shots = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        mask = np.full((h, w), 255, np.uint8)
        for t in texts:  # still captions would hide a camera move
            if t["start_frame"] < b and t["end_frame"] > a:
                x0, x1 = (t["x"] - t["w"] / 2 - .03) * w, (t["x"] + t["w"] / 2 + .03) * w
                y0, y1 = (t["y"] - t["h"] / 2 - .02) * h, (t["y"] + t["h"] / 2 + .02) * h
                mask[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1] = 0
        # Frames inside a transition are not the shot's own movement.
        head = marks[i - 1]["frames"] // 2 if i else 0
        tail = marks[i]["frames"] // 2 if i < len(marks) else 0
        a2, b2 = (a + head, b - tail) if b - tail - a - head > 4 else (a, b)
        trans = {"type": "cut", "frames": 0} if i == 0 else {k: v for k, v in marks[i - 1].items() if k != "frame"}
        shots.append({"id": i + 1, "ref_shot": i + 1, "start_frame": a, "end_frame": b, "transition_in": trans,
                      "motion": detect.shot_motion(sig, a2, b2, mask), "look": detect.shot_look(sig, a2, b2), "clip": None})
    return shots


def framing(frame):
    """How the shot is framed, which our own shot should copy: is there a person, how large, where."""
    who = [d for d in vision.detect(frame, .45) if d["kind"] == "person"]
    h, w = frame.shape[:2]
    if not who:
        return {"person": False, "people": 0, "size": 0.0, "x": .5}
    x0, y0, x1, y1 = max((d["box"] for d in who), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return {"person": True, "people": len(who), "size": round((y1 - y0) / h * min(1, (x1 - x0) / w * 3), 3), "x": round((x0 + x1) / 2 / w, 3)}


def shape(info):
    """Output size: the reference's own shape, with a short side of 1080."""
    k = 1080 / min(info["width"], info["height"])
    w, h = media.even(info["width"] * k), media.even(info["height"] * k)
    if abs(w / h - 9 / 16) < .012:
        return 1080, 1920
    if max(w, h) > 2160:
        k = 2160 / max(w, h)
        w, h = media.even(w * k), media.even(h * k)
    return w, h


def analyse(proxy, sound=None, duration=None, want_text=True, masks_dir=None, want_effects=True):
    """Pattern of a constant-fps proxy. `sound` is the file to read the beat from."""
    info = media.probe(proxy)
    pool = ThreadPoolExecutor(1)  # beat tracking spends seconds warming up; let it overlap the rest
    listening = pool.submit(audio.beats, sound, duration or info["duration"]) if sound else None
    sig = detect.scan(info)
    n, fps = sig["frames"], sig["fps"]
    frames = text.Frames(info)
    marks = detect.find_transitions(proxy, sig, lambda c: effects.not_a_cut(frames, c))
    signs, found, title = [], [], None
    texts = text.find_texts(info, [m["frame"] for m in marks], frames=frames, signs=signs) if want_text else []
    if want_text:
        title, used = captions.find_title(frames, texts, make_shots(sig, marks, texts), sig)
        texts = [t for t in texts if t["id"] not in used]
        if captions.looks_wordy(texts, n, fps) and (wordy := captions.find_words(frames, info, [m["frame"] for m in marks], fps)):
            inside = lambda t: any(w["start_frame"] < t["end_frame"] and w["end_frame"] > t["start_frame"] and abs(w["y"] - t["y"]) < .05 for w in wordy["words"])
            texts = [t for t in texts if not inside(t)]
            found.append(wordy)
        for i, t in enumerate(texts, 1):
            t["id"] = f"t{i}"
    if want_effects:
        over = texts + (found[0]["words"] if found else [])
        found += effects.find_effects(frames, sig["thumbs"], [0, *(m["frame"] for m in marks), n], fps, title, masks_dir, over)
        found += [{"type": "negative", "id": f"neg{i}", "start_frame": int(a), "end_frame": int(b)} for i, (a, b) in enumerate(detect.negatives(sig), 1)]
        # The tiles of a grid arriving are not cuts.
        marks = [m for m in marks if not any(g["type"] == "grid" and g["start_frame"] < m["frame"] < g["end_frame"] for g in found)]
    if title:
        found.insert(0, title)
    beat = listening.result() if listening else {"tempo_bpm": None, "beats": [], "confidence": 0.0}
    beat = audio.settle_phase(beat, [m["frame"] / fps for m in marks], duration or info["duration"])
    shots = make_shots(sig, marks, texts)
    if want_effects:
        for s in shots:
            s["framing"] = framing(frames[(s["start_frame"] + s["end_frame"]) // 2])
        vision.release()
    on_beat = [min(abs(m["frame"] / fps - t) for t in beat["beats"]) <= 1.5 / fps for m in marks] if beat["beats"] else []
    beat["cuts_on_beat"] = round(float(np.mean(on_beat)), 3) if on_beat else None
    take = np.linspace(0, n - 1, min(60, n)).astype(int)
    width, height = shape(info)
    plan = {"schema": 2, "kind": "pattern",
            "reference": {"frames": n, "fps": info["fps"], "duration": round(n / fps, 4)},
            "output": {"width": width, "height": height, "fps": info["fps"], "audio": "none"},
            "beat": beat, "look": color.look([sig["thumbs"][k].astype(np.uint8) for k in take]),
            "shots": shots, "texts": texts, "effects": sorted(found, key=lambda e: e["start_frame"]),
            "scene_writing": [{"text": e["text"], "start_frame": e["start"], "end_frame": e["end"]} for e in signs]}
    return refresh_times(renumber(plan)), sig


def sheet(proxy, plan, out):
    """First, middle and last frame of every shot, for Claude to look at."""
    info = media.probe(proxy)
    h = media.even(270 * info["height"] / info["width"])
    want = {}
    for s in plan["shots"]:
        a, b = s["start_frame"], s["end_frame"]
        for tag, f in (("a", a), ("b", (a + b) // 2), ("c", b - 1)):
            want.setdefault(f, []).append((s["id"], tag))
    got = {}
    for i, f in enumerate(media.read_frames(info, 270, h, info["fps"])):
        for key in want.get(i, []):
            got[key] = f
    files, rows, per = [], [], 4
    for s in plan["shots"]:
        cells = [got.get((s["id"], t), np.zeros((h, 270, 3), np.uint8)) for t in "abc"]
        row = np.hstack(cells)
        bar = np.full((30, row.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, f"shot {s['id']}  {s['start']:.2f}-{s['end']:.2f}s  {s['motion']['label']}  in: {s['transition_in']['type']}",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, row]))
    for k in range(0, len(rows), per):
        pair = rows[k:k + per]
        pair += [np.zeros_like(rows[0])] * (len(pair) % 2)
        grid = np.vstack([np.hstack(pair[i:i + 2]) for i in range(0, len(pair), 2)])
        p = Path(out) / f"shots_{k // per + 1}.jpg"
        cv2.imwrite(str(p), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        files.append(str(p))
    return files


def correct(project, add, remove):
    """Add or remove cuts by hand (times in seconds), then measure the shots again."""
    plan = load_plan(project.pattern)
    info = media.probe(project.reference / "proxy.mp4")
    sig = detect.scan(info)
    fps, n = sig["fps"], sig["frames"]
    marks = [{"frame": s["start_frame"], **s["transition_in"]} for s in plan["shots"][1:]]
    for t in remove:
        near = min(marks, key=lambda m: abs(m["frame"] - t * fps), default=None)
        if near is None or abs(near["frame"] - t * fps) > .25 * fps:
            raise cli.ToolError(f"There is no cut near {t}s", f"Cuts: {[round(m['frame'] / fps, 2) for m in marks]}")
        marks.remove(near)
    for t in add:
        f = round(t * fps)
        if not 1 < f < n - 1 or any(abs(m["frame"] - f) < 3 for m in marks):
            raise cli.ToolError(f"Cannot add a cut at {t}s", "It is outside the video or there is one already.")
        marks.append({"frame": f, "frames": 0, "type": "cut"})
    plan["shots"] = make_shots(sig, sorted(marks, key=lambda m: m["frame"]), plan["texts"])
    frames = text.Frames(info)
    for s in plan["shots"]:
        s["framing"] = framing(frames[(s["start_frame"] + s["end_frame"]) // 2])
    vision.release()
    for e in plan.get("effects", []):
        if "shot" in e:
            e["shot"] = next(s["id"] for s in plan["shots"] if e["start_frame"] < s["end_frame"])
    return refresh_times(plan)


def effect_line(e):
    """One effect in a few words, for Claude to check against the pictures."""
    extra = {"object_flash": lambda: e["object"] + (" (again)" if e.get("repeats") else ""), "letter_flash": lambda: f"letter {e['letter']}",
             "silhouette": lambda: "outline of the next shot's person", "grid": lambda: f"{e['rows']}x{e['cols']}, {len(e['tiles'])} tiles",
             "word_captions": lambda: f"{len(e['words'])} words, {e['script_words']} in script"}.get(e["type"], lambda: "")()
    return f"{e['id']}: {e['type']} {e['start']:.2f}-{e['end']:.2f}s (frames {e['start_frame']}-{e['end_frame'] - 1}) {extra}".strip()


def report(project, plan, files):
    return {"project": project.name, "pattern": str(project.pattern), "duration": plan["duration"], "fps": plan["output"]["fps"],
            "shots": [{"id": s["id"], "start": s["start"], "end": s["end"], "transition_in": s["transition_in"]["type"],
                       "motion": s["motion"]["label"]} for s in plan["shots"]],
            "tempo_bpm": plan["beat"]["tempo_bpm"], "beat_confidence": plan["beat"]["confidence"],
            "cuts_on_beat": plan["beat"]["cuts_on_beat"],
            "texts": [{k: t[k] for k in ("id", "reference_text", "start", "end", "x", "y", "size", "color", "box")} for t in plan["texts"]],
            "title": next(({k: e.get(k) for k in ("reference_text", "start", "end", "behind", "entrance", "font", "color", "subline")} for e in plan.get("effects", []) if e["type"] == "title"), None),
            "effects": [effect_line(e) for e in plan.get("effects", []) if e["type"] != "title"],
            "scene_writing_ignored": [s["text"] for s in plan.get("scene_writing", [])], "output": plan["output"],
            "look_at": files,
            "next": "Open the look_at images. Correct shots or texts in the pattern if they are wrong, then index the clips."}


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("reference", nargs="?", help="video file of the reel to match")
    ap.add_argument("--add-cut", type=float, action="append", default=[], metavar="SECONDS", help="correct a finished analysis: a cut it missed")
    ap.add_argument("--remove-cut", type=float, action="append", default=[], metavar="SECONDS", help="correct a finished analysis: a cut that is not one")
    ap.add_argument("--project", required=True)
    ap.add_argument("--no-ocr", action="store_true", help="skip text reading; Claude reads the frames instead")
    ap.add_argument("--delete-source", action="store_true", help="delete the reference file afterwards (used for links)")
    a = ap.parse_args()
    if a.add_cut or a.remove_cut:
        project = Project(a.project)
        plan = correct(project, a.add_cut, a.remove_cut)
        write_json(project.pattern, plan)
        for old in (project.reference / "frames").glob("shots_*.jpg"):
            old.unlink()
        return report(project, plan, sheet(project.reference / "proxy.mp4", plan, project.reference / "frames"))
    if not a.reference:
        raise cli.ToolError("Which video should be analysed?")
    info = media.probe(a.reference)
    if info["duration"] > 300:
        raise cli.ToolError("That video is over 5 minutes long", "ReelMatch is for short reels. Trim it first.")
    project = Project(a.project, create=True)
    ref = project.reference
    if ref.exists():
        for old in ("frames", "masks", "proxy.mp4", "edit_plan.json"):
            p = ref / old
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    (ref / "frames").mkdir(parents=True)
    (ref / "masks").mkdir()
    cli.log("Making a working copy...")
    proxy = ref / "proxy.mp4"
    media.make_proxy(info, proxy, media.even(540 * info["width"] / min(info["width"], info["height"])))
    cli.log("Finding cuts, beats, text and effects...")
    plan, _ = analyse(proxy, info["path"] if info["has_audio"] else None, info["duration"], not a.no_ocr, ref / "masks")
    plan["reference"].update(name="linked reel" if a.delete_source else info["name"], from_link=a.delete_source, path=None if a.delete_source else info["path"],
                             width=info["width"], height=info["height"], variable_fps=info["vfr"])
    write_json(project.pattern, plan)
    files = sheet(proxy, plan, ref / "frames")
    if a.delete_source:
        Path(info["path"]).unlink()
    return report(project, plan, files)


if __name__ == "__main__":
    cli.main(run)
