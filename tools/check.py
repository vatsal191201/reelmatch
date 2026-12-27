#!/usr/bin/env python3
"""Compare a finished edit with its reference: side by side, plus measured timing."""
import shutil

import cv2
import numpy as np

from rm_core import cli, detect, effects, layer_check, media, text
from rm_core.plan import Project, fps_of, layered, load_plan, total_frames, write_json


def put(im, words, x, y, size=.5, colour=(255, 255, 255)):
    cv2.putText(im, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def reference_frame(plan, pattern, f):
    """Reference frame showing the same point of the same shot as our frame f (None if ours alone)."""
    shot = next(s for s in plan["shots"] if s["start_frame"] <= f < s["end_frame"])
    ref = next((r for r in pattern["shots"] if r["id"] == shot.get("ref_shot")), None)
    if ref is None:
        return None
    if shot["end_frame"] - shot["start_frame"] == ref["end_frame"] - ref["start_frame"]:
        return ref["start_frame"] + f - shot["start_frame"]
    u = (f - shot["start_frame"]) / (shot["end_frame"] - shot["start_frame"])
    return ref["start_frame"] + int(u * (ref["end_frame"] - ref["start_frame"]))


def side_by_side(plan, pattern, proxy, video, out):
    """Write the paired video and contact sheet; both sides show matching moments."""
    fps, n = fps_of(plan), total_frames(plan)
    ri = media.probe(proxy)
    size = lambda i: (lambda k: (media.even(i["width"] * k), media.even(i["height"] * k)))(min(480 / i["width"], 640 / i["height"]))
    (w, h), (rw0, rh0) = size(plan["output"]), size(ri)
    w, h = max(w, rw0), max(h, rh0)  # each side keeps its own shape
    ow, oh = size(plan["output"])
    k = min(w / ri["width"], h / ri["height"])
    rw, rh = media.even(ri["width"] * k), media.even(ri["height"] * k)
    ref = []  # JPEG keeps a minute of reference in little memory, and shots may be out of order
    for f in media.read_frames(ri, rw, rh, ri["fps"]):
        ref.append(cv2.imencode(".jpg", f)[1])
    want = {}
    for s in plan["shots"]:
        a, b = s["start_frame"], s["end_frame"]
        want.setdefault((a + b) // 2, []).append(("mid", s["id"]))
    cells = {}
    path = out / "side_by_side.mp4"
    with media.Writer(path, 2 * w + 8, h + 36, fps, draft=True) as sink:
        for i, ours in enumerate(media.read_frames(media.probe(video), ow, oh, fps)):
            if i >= n:
                break
            r = reference_frame(plan, pattern, i)
            left = np.zeros((h, w, 3), np.uint8)
            if r is not None and r < len(ref):
                p = cv2.imdecode(ref[r], cv2.IMREAD_COLOR)
                y, x = (h - rh) // 2, (w - rw) // 2
                left[y:y + rh, x:x + rw] = p
            canvas = np.full((h + 36, 2 * w + 8, 3), 24, np.uint8)
            canvas[36:, :w] = left
            y, x = 36 + (h - oh) // 2, w + 8 + (w - ow) // 2
            canvas[y:y + oh, x:x + ow] = ours
            shot = next(s for s in plan["shots"] if s["start_frame"] <= i < s["end_frame"])
            put(canvas, "REFERENCE", 8, 24)
            put(canvas, f"OURS  shot {shot['id']}  {i / float(fps):.2f}s", w + 16, 24)
            sink.write(canvas)
            for key in want.get(i, []):
                cells[key] = canvas
    row = [cv2.resize(cells[("mid", s["id"])], None, fx=.62, fy=.62, interpolation=cv2.INTER_AREA) for s in plan["shots"]]
    files = []
    for k in range(0, len(row), 12):
        page = row[k:k + 12]
        page += [np.full_like(row[0], 24)] * (-len(page) % 4)
        page = [cv2.copyMakeBorder(c, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for c in page]
        p = out / f"side_by_side_{k // 12 + 1}.jpg"
        cv2.imwrite(str(p), np.vstack([np.hstack(page[i:i + 4]) for i in range(0, len(page), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
        files.append(str(p))
    return str(path), files


def match_cuts(planned, measured, reach):
    """Pair each planned cut with the nearest cut actually seen in the rendered file."""
    left, found = list(measured), {}
    # Closest pairs first: a cut too faint to see must not take its neighbour's in a fast burst, and so on down the line.
    for _, c, m in sorted((abs(m - c), c, m) for c in planned for m in measured if abs(m - c) <= reach):
        if c not in found and m in left:
            left.remove(m)
            found[c] = m
    out = [(c, found.get(c)) for c in planned]
    return out, left


def compare(plan, pattern, video, want_text=True, work=None):
    info = media.probe(video)
    fps, problems, notes = float(fps_of(plan)), [], []
    out = plan["output"]
    if (info["width"], info["height"]) != (out["width"], out["height"]):
        problems.append(f"Size is {info['width']}x{info['height']}, expected {out['width']}x{out['height']}")
    if info["has_audio"] != (out["audio"] == "clips"):
        problems.append("Audio track present" if info["has_audio"] else "Clip sound is missing")
    small = work / "ours_proxy.mp4"
    media.make_proxy(info, small, media.even(540 * info["width"] / min(info["width"], info["height"])))
    sig = detect.scan(media.probe(small))
    if abs(sig["frames"] - total_frames(plan)) > 0:
        problems.append(f"Video has {sig['frames']} frames, the plan has {total_frames(plan)}")
    frames = text.Frames(media.probe(small))
    seen = [m["frame"] for m in detect.find_transitions(small, sig, lambda c: effects.not_a_cut(frames, c))]
    planned = [s["start_frame"] for s in plan["shots"][1:]]
    pairs, extra = match_cuts(planned, seen, max(3, round(fps * .15)))
    by_ref = {s["id"]: s for s in pattern["shots"]}
    same_order = [s.get("ref_shot") for s in plan["shots"]] == [s["id"] for s in pattern["shots"]]
    cuts = []
    for s, (c, m) in zip(plan["shots"][1:], pairs):
        ref = by_ref.get(s.get("ref_shot"))
        row = {"into_shot": s["id"], "planned": round(c / fps, 4), "measured_frames_off_plan": None if m is None else m - c}
        if ref and same_order:
            row["reference"] = ref["start"]
            row["frames_off_reference"] = (c if m is None else m) - ref["start_frame"]
        cuts.append(row)
        if m is None:
            notes.append(f"The cut into shot {s['id']} is hard to see: the two clips look alike there. Consider swapping one.")
        elif abs(m - c) > 1:
            problems.append(f"The cut into shot {s['id']} landed {m - c:+d} frames from the plan")
    grids = [e for e in plan.get("effects", []) if e["type"] == "grid"]
    extra = [e for e in extra if not any(g["start_frame"] <= e <= g["end_frame"] for g in grids)]  # tiles arriving
    for e in extra:
        notes.append(f"Something jumps at {e / fps:.2f}s that is not one of our cuts. Look at it.")
    off = [abs(c["frames_off_reference"]) for c in cuts if "frames_off_reference" in c]
    luma = sig["greys"].mean((1, 2))
    allowed = np.zeros(len(luma), bool)
    for s in plan["shots"]:
        if s["transition_in"]["type"] == "fade_black":
            allowed[max(0, s["start_frame"] - s["transition_in"]["frames"]):s["start_frame"] + s["transition_in"]["frames"]] = True
    if ((luma < 6) & ~allowed).any():
        problems.append(f"Black frames at {np.flatnonzero((luma < 6) & ~allowed)[0] / fps:.2f}s")
    texts = []
    if want_text and plan["texts"]:
        found = text.find_texts(media.probe(small), planned, frames=frames)
        for t in plan["texts"]:
            if not t["text"].strip():
                problems.append(f"Text {t['id']} has no words yet")
                continue
            ref = next((r for r in pattern["texts"] if r["id"] == t["id"]), None)
            hits = [f for f in found if abs(f["y"] - t["y"]) < .06 and f["start_frame"] < t["end_frame"] and f["end_frame"] > t["start_frame"]]
            hit = max(hits, key=lambda f: text._alike(f["reference_text"], t["text"]), default=None)
            row = {"id": t["id"], "words": t["text"], "start": t["start"], "end": t["end"], "readable": bool(hit)}
            if hit:
                row.update(start_frames_off_plan=hit["start_frame"] - t["start_frame"], end_frames_off_plan=hit["end_frame"] - t["end_frame"])
            else:
                notes.append(f"Text {t['id']} could not be read back from the video. Check it stands out from the picture.")
            if ref and same_order:
                row.update(frames_off_reference=[t["start_frame"] - ref["start_frame"], t["end_frame"] - ref["end_frame"]])
            if t["text"].split() == t.get("reference_text", "").split():
                notes.append(f"Text {t['id']} repeats the reference's own words.")
            texts.append(row)
    return {"passed": not problems, "problems": problems, "notes": notes,
            "shots": {"reference": len(pattern["shots"]), "ours": len(plan["shots"])},
            "duration": {"reference": pattern["duration"], "ours": round(sig["frames"] / fps, 4)},
            "worst_cut_frames_off_reference": max(off) if off else None,
            "cuts_seen": f"{sum(m is not None for _, m in pairs)} of {len(pairs)}", "cuts": cuts, "texts": texts,
            "format": f"{info['width']}x{info['height']} {info['fps']}fps, " + ("clip sound" if info["has_audio"] else "no audio")}


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("--project", required=True)
    ap.add_argument("--version", type=int)
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()
    project = Project(a.project)
    d = project.version_dir(a.version)
    video = d / "reel.mp4"
    if not video.exists():
        raise cli.ToolError(f"{d.name} was never rendered")
    plan = load_plan(d / "edit_plan.json")
    out = d / "check"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    proxy = project.reference / "proxy.mp4"
    if layered(plan):
        proxy = proxy if proxy.exists() else None
        report = layer_check.report(plan, video, proxy, out)
        movie, files = layer_check.pairs(plan, video, proxy, out)
        write_json(out / "report.json", report)
        return {"project": project.name, "version": int(d.name[1:]), **report, "side_by_side_video": movie, "look_at": files,
                "next": "Open the look_at images (s1, s2, ... name the places) and full-size frames of anything doubtful before telling the user anything."}
    alone = plan["kind"] == "talk" or not proxy.exists()
    pattern = plan if alone else load_plan(project.pattern)
    report = compare(plan, pattern, video, not a.no_ocr and plan["kind"] != "talk", out)
    movie, files = side_by_side(plan, pattern, video if alone else proxy, video, out)
    (out / "ours_proxy.mp4").unlink(missing_ok=True)
    if alone:
        report["notes"].append("There is no reference to compare with, so both sides show our edit.")
    write_json(out / "report.json", report)
    return {"project": project.name, "version": int(d.name[1:]), **report, "side_by_side_video": movie, "look_at": files,
            "next": "Open the look_at images before telling the user anything."}


if __name__ == "__main__":
    cli.main(run)
