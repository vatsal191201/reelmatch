#!/usr/bin/env python3
"""Cut a talking-to-camera video down to its best lines."""
from pathlib import Path

import cv2
import numpy as np

from rm_core import cli, footage, media, render, speech
from rm_core.plan import Project, read_json, refresh_times, write_json

PROMPT = "Um, so, uh, I think, er, let me start again. Um, okay."  # nudges the model to write hesitations down


def transcribe(files, model, language=None):
    from faster_whisper import WhisperModel
    engine = WhisperModel(model, device="auto", compute_type="int8")
    words = []
    for f in files:
        info = media.probe(f)
        if not info["has_audio"]:
            raise cli.ToolError(f"{info['name']} has no sound")
        cli.log(f"Listening to {info['name']}...")
        sound = media.read_audio(info["path"], rate=16000, channels=1)[:, 0].copy()
        found, _ = engine.transcribe(sound, word_timestamps=True, language=language, initial_prompt=PROMPT if language in (None, "en") else None,
                                     condition_on_previous_text=False, vad_filter=True)
        for seg in found:
            for w in seg.words:
                words.append({"i": len(words), "file": info["path"], "text": w.word.strip(), "start": round(float(w.start), 3),
                              "end": round(float(w.end), 3), "p": round(float(w.probability), 3)})
    if not words:
        raise cli.ToolError("No speech found")
    return words


class Edges:
    """Nudges cut points to where the voice really starts and stops."""

    def __init__(self):
        self.level = {}

    def envelope(self, path):
        if path not in self.level:
            y = media.read_audio(path, rate=16000, channels=1)[:, 0]
            y = y[:len(y) // 160 * 160].reshape(-1, 160)
            db = 20 * np.log10(np.sqrt((y ** 2).mean(1)) + 1e-6)
            self.level[path] = (db, np.percentile(db, 95) - 28)
        return self.level[path]

    def grow(self, path, a, b, floor, ceiling):
        db, gate = self.envelope(path)
        i, j = int(a * 100), min(len(db) - 1, int(b * 100))
        lo, hi = max(int(floor * 100), i - 20, 0), min(int(ceiling * 100), j + 30, len(db))
        while i > lo and db[i - 1] > gate:
            i -= 1
        while j < hi and db[j] > gate:
            j += 1
        return max(floor, i / 100 - .05), min(ceiling, j / 100 + .09)


def build(lines, words, captions, punch=True):
    """Kept lines -> an edit plan whose shots are pieces of speech."""
    files = list(dict.fromkeys(w["file"] for w in words))
    infos = {f: media.probe(f) for f in files}
    fps = media.Fraction(infos[files[0]]["fps"])
    if fps > 30:
        fps = media.nearest_fps(fps / 2)
    edges, shots, texts, at = Edges(), [], [], 0
    pieces = [(l, s) for l in lines if l["keep"] for s in speech.spans(l)]
    for n, (line, piece) in enumerate(pieces):
        path, first, last = piece[0]["file"], piece[0], piece[-1]
        before = words[first["i"] - 1]["end"] if first["i"] and words[first["i"] - 1]["file"] == path else 0
        after = words[last["i"] + 1]["start"] if last["i"] + 1 < len(words) and words[last["i"] + 1]["file"] == path else infos[path]["duration"]
        a, b = edges.grow(path, first["start"], last["end"], min(before, first["start"]), max(after, last["end"]))
        frames = max(3, round((b - a) * float(fps)))
        frames = min(frames, int((infos[path]["duration"] - a) * float(fps)))
        if frames < 3:
            continue
        z = 1.08 if punch and len(shots) % 2 else 1.0  # alternate framing makes jump cuts look meant
        shots.append({"id": n + 1, "line": line["id"], "start_frame": at, "end_frame": at + frames, "transition_in": {"type": "cut", "frames": 0},
                      "motion": {"label": "static", "zoom": 1.0, "pan_x": 0, "pan_y": 0, "energy": 0},
                      "clip": {"path": path, "in": round(a, 4), "speed": 1.0, "zoom": [z, z], "focus_x": .5, "focus_y": .5}})
        if captions:
            group = []
            for k, w in enumerate(piece):
                group.append(w)
                long = sum(len(x["text"]) + 1 for x in group) > 16 or len(group) == 4
                if long or k == len(piece) - 1 or w["text"][-1:] in ".!?,":
                    s = at + max(0, round((group[0]["start"] - a) * float(fps)))
                    e = at + frames if k == len(piece) - 1 else at + min(frames, round((piece[k + 1]["start"] - a) * float(fps)))
                    if texts and texts[-1]["end_frame"] > s:
                        texts[-1]["end_frame"] = max(texts[-1]["start_frame"] + 1, s)
                    if e > s:
                        texts.append({"id": f"c{len(texts) + 1}", "text": " ".join(x["text"] for x in group).strip(), "start_frame": s, "end_frame": e,
                                      "x": .5, "y": .72, "size": .038, "font": "bold", "align": "center", "color": "#ffffff", "box": None,
                                      "outline": True, "shadow": False, "fade_frames": 0})
                    group = []
        at += frames
    if not shots:
        raise cli.ToolError("Nothing is left to keep")
    for f in files:  # frame the speaker, once per file so the crop does not jump about
        info, seen = infos[f], []
        for t in np.linspace(.1, .9, 7) * info["duration"]:
            h = media.even(480 * info["height"] / info["width"])
            for im in media.read_frames(info, 480, h, 10, start=float(t), count=1):
                area, x, y = footage.faces(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
                if area:
                    seen.append((x, y))
        if seen:
            x, y = np.median(seen, axis=0)
            for s in shots:
                if s["clip"]["path"] == f:
                    s["clip"].update(focus_x=round(float(x), 3), focus_y=round(float(y), 3))
    plan = {"schema": 1, "kind": "talk", "output": {"width": 1080, "height": 1920, "fps": str(fps), "audio": "clips"},
            "shots": shots, "texts": texts}
    for i, s in enumerate(shots, 1):
        s["id"] = i
    return refresh_times(plan)


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("files", nargs="+", help="video file(s), in speaking order")
    ap.add_argument("--project", required=True)
    ap.add_argument("--length", type=float, help="target length in seconds")
    ap.add_argument("--captions", action="store_true", help="burn in captions")
    ap.add_argument("--keep", help="exact line numbers to use, in order, e.g. 1,4,5,9 (overrides automatic choice)")
    ap.add_argument("--list", action="store_true", help="only show the lines and choices, render nothing")
    ap.add_argument("--no-punch", action="store_true", help="no alternating close-ups on jump cuts")
    ap.add_argument("--model", default="small", help="faster-whisper model: tiny, base, small, medium...")
    ap.add_argument("--language", help="e.g. en, hi, fr (default: detect)")
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    files = [str(Path(f).expanduser().resolve()) for f in a.files]
    for f in files:
        media.probe(f)
    project = Project(a.project, create=True)
    cache = project.dir / "transcript.json"
    key = {"files": [[f, Path(f).stat().st_size, int(Path(f).stat().st_mtime)] for f in files], "model": a.model, "language": a.language}
    known = read_json(cache) if cache.exists() else {}
    words = known["words"] if known.get("key") == key else transcribe(files, a.model, a.language)
    write_json(cache, {"key": key, "words": words})
    lines = speech.judge(speech.to_lines(words))
    if a.keep:
        try:
            order = [int(x) for x in a.keep.split(",")]
        except ValueError:
            raise cli.ToolError("--keep needs line numbers like 1,4,5")
        by = {l["id"]: l for l in lines}
        if missing := [x for x in order if x not in by or not by[x]["kept"]]:
            raise cli.ToolError(f"No usable line {missing}")
        for l in lines:
            l["keep"], l["reason"] = l["id"] in order, "" if l["id"] in order else "not chosen"
        use = [by[x] for x in order]
    else:
        use = speech.fit(lines, a.length)
    table = [{"line": l["id"], "file": Path(l["words"][0]["file"]).name, "at": l["words"][0]["start"], "seconds": round(speech.seconds(l), 2) if l["kept"] else 0,
              "text": l["text"] or " ".join(w["text"] for w in l["words"]), "keep": l["keep"], "why": l["reason"]} for l in lines]
    if a.list:
        return {"project": project.name, "lines": table, "length_if_rendered": round(sum(speech.seconds(l) for l in use if l["keep"]), 1),
                "next": "Pick the best lines yourself and pass them with --keep, or accept these."}
    plan = build(use, words, a.captions, not a.no_punch)
    n, _, plan = project.save_version(plan, f"talking edit, target {a.length or 'any'}s", project.current() if project.versions() else None)
    video, warnings = render.render_version(project, n, plan, a.draft)
    if a.length and plan["duration"] < a.length * .85:
        warnings.append(f"Only {plan['duration']:.1f}s of usable speech for a {a.length:.0f}s target. Nothing was padded.")
    if a.length and plan["duration"] > a.length * 1.1:
        warnings.append(f"It is {plan['duration']:.1f}s, over the {a.length:.0f}s target. Drop a line with --keep.")
    return {"project": project.name, "version": n, "video": video, "duration": plan["duration"], "target": a.length, "lines": table, "warnings": warnings,
            "next": "Run check, read the kept lines in order, and make sure they still make sense together."}


if __name__ == "__main__":
    cli.main(run)
