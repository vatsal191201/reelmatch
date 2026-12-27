#!/usr/bin/env python3
"""An outside look at a finished edit. Sees two video files and nothing else: no plan, no reasons, no history."""
import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np

import analyze_reference
from rm_core import agree, cli, media, subject, text, vision
from rm_core.plan import write_json


def watch(path, work):
    """Everything the reviewer can measure about one video."""
    info = media.probe(path)
    small = Path(work) / f"{len(list(Path(work).iterdir()))}.mp4"
    media.make_proxy(info, small, media.even(540 * info["width"] / min(info["width"], info["height"])))
    plan, _ = analyze_reference.analyse(small)
    return plan, text.Frames(media.probe(small))


def readable_shots(plan):
    """Shots long enough to take in."""
    fps = float(media.Fraction(plan["output"]["fps"]))
    return [s for s in plan["shots"] if s["end_frame"] - s["start_frame"] >= .24 * fps]


def heads(frame):
    """Boxes of heads: the top of every person who is standing or sitting up, and any face found."""
    h, w = frame.shape[:2]
    out = []
    for d in vision.detect(frame, .4):
        x0, y0, x1, y1 = d["box"]
        if d["kind"] != "person" or y1 - y0 < .1 * h:
            continue
        tall, wide = y1 - y0, x1 - x0
        part = min(.24 * tall if tall > 1.6 * wide else .42 * tall, .9 * wide)
        out.append((x0, y0, x1, y0 + part, tall))
    return out


def words_on_heads(plan, frames):
    """Text laid over somebody's head. A title standing behind people is not laid over them, so it does not count."""
    seen = []
    items = [(t["reference_text"], t) for t in plan["texts"]]
    items += [(w["reference_text"], w) for e in plan["effects"] if e["type"] == "word_captions" for w in e["words"]]
    items += [(e["reference_text"], e) for e in plan["effects"] if e["type"] == "title" and not e["behind"]]
    # Finding people is the slow part, so each frame is searched once. A wall of tiles can carry a label per tile: those share a fixed set of frames.
    found, step = {}, max(1, round(max((t["end_frame"] for _, t in items), default=0) / 120)) if len(items) > 20 else 1
    for words, t in items:
        a, b = t["start_frame"], t["end_frame"]
        when = np.linspace(a, b - 1, max(2, min(7, (b - a) // 5))).astype(int)
        for k in np.unique(np.clip(np.round(when / step).astype(int) * step, a, b - 1)):
            f = frames[int(k)]
            if k not in found:
                found[k] = heads(f)
            h, w = f.shape[:2]
            x0, x1, y0, y1 = (t["x"] - t["w"] / 2) * w, (t["x"] + t["w"] / 2) * w, (t["y"] - t["h"] / 2) * h, (t["y"] + t["h"] / 2) * h
            for hx0, hy0, hx1, hy1, _ in found[k]:
                across, down = min(x1, hx1) - max(x0, hx0), min(y1, hy1) - max(y0, hy0)
                if across > .3 * (hx1 - hx0) and down > .18 * min(hy1 - hy0, y1 - y0) and down > 2:
                    seen.append({"words": words, "frame": int(k)})
                    break
    return seen


def legibility(plan, frames):
    """Contrast between each text and what is right around it, at its weakest moment."""
    from PIL import ImageColor
    from rm_core.stage import contrast
    out = []
    for t in plan["texts"]:
        ours, worst = np.float32(ImageColor.getrgb(t["color"])[::-1]), 99.0
        for k in np.unique(np.linspace(t["start_frame"], t["end_frame"] - 1, 5).astype(int)):
            f = frames[int(k)]
            h, w = f.shape[:2]
            y0, y1, x0, x1 = (t["y"] - t["h"] / 2) * h, (t["y"] + t["h"] / 2) * h, (t["x"] - t["w"] / 2) * w, (t["x"] + t["w"] / 2) * w
            box = f[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1].reshape(-1, 3)
            around = box[np.abs(box.astype(np.float32) - ours).max(1) > 60]
            if len(around) > .2 * len(box):
                worst = min(worst, contrast(ours, np.median(around, 0)))
        out.append({"words": t["reference_text"], "contrast": round(float(worst), 2)})
    return out


def story(plan, frames, topic=None):
    """What each shot shows, and in which light."""
    shots = readable_shots(plan)
    looks = [subject.unit(vision.describe([frames[int(a + (b - a) * u)] for u in (.25, .75)]).mean(0)) for a, b in ((s["start_frame"], s["end_frame"]) for s in shots)]
    looks = np.stack(looks)
    length = np.array([s["end_frame"] - s["start_frame"] for s in shots], float)
    main, part = subject.main_topic(looks, np.sqrt(length))
    main, part = (topic, 1.0) if topic else (main, part)
    strange = subject.misfit(looks, main) if part >= .4 else np.zeros(len(shots))
    kinds = subject.share(np.stack([subject.likeness(looks, t) for t in subject.TOPICS], 1))
    light = subject.light(looks)
    return shots, {"topic": main, "share": round(part, 2)}, strange, [(subject.TOPICS[k.argmax()], float(k.max())) for k in kinds], light


def backwards(light):
    """How often the day runs backwards, counting only shots whose light is clear: night to day, sunset to day, night to sunset."""
    clear = [(i, int(l)) for i, l in enumerate(light) if l >= 0]
    return [(i, j, a, b) for (i, a), (j, b) in zip(clear, clear[1:]) if b < a]


def judge(ref, ours, ours_frames, topic=None):
    fails, minor = [], []
    a, b = ref["output"], ours["output"]
    if abs(a["width"] / a["height"] - b["width"] / b["height"]) > .03:
        minor.append(f"The shape differs: the reference is {a['width']}x{a['height']}, this is {b['width']}x{b['height']}.")
    fps = float(media.Fraction(b["fps"]))
    cuts = agree.cuts(ref, ours)
    if cuts["matched"] < .8 * max(cuts["a"], 1):
        fails.append(f"Only {cuts['matched']} of the reference's {cuts['a']} cuts are where they should be.")
    elif cuts["matched"] < cuts["a"]:
        minor.append(f"{cuts['a'] - cuts['matched']} of {cuts['a']} cuts could not be matched.")
    effects = agree.summary(agree.effects(ref, ours))
    for kind, n in effects.items():
        if n["in_a"] and not n["in_b"]:
            fails.append(f"The reference's {kind.replace('_', ' ')} is missing.")
        elif n["matched"] < .6 * n["in_a"]:
            minor.append(f"{kind.replace('_', ' ')}: {n['matched']} of {n['in_a']} found.")
    if len(ref["texts"]) and not ours["texts"] and not any(e["type"] == "title" for e in ours["effects"]):
        fails.append("The reference has words on screen; none can be read here.")
    shots, main, strange, kinds, light = story(ours, ours_frames, topic)
    at = lambda s: f"{s['start_frame'] / fps:.1f}s"
    for s, odd, (kind, sure) in zip(shots, strange, kinds):
        if (odd >= .8 or kind == "food and drink" and odd >= .4) and kind != main["topic"] and sure > .5:
            # A plate of food belongs in most stories; a mountain in a beach reel does not.
            (minor if kind == "food and drink" else fails).append(f"The shot at {at(s)} shows {kind}; the rest is about {main['topic']}.")
    back = backwards(light)
    names = subject.ORDER
    big = [x for x in back if x[2] - x[3] >= 1]
    if len(big) >= 2 or any(x[2] == 2 and x[3] == 0 for x in big):
        fails.append("The story jumps back and forth in time: " + ", ".join(f"{names[x]} then {names[y]} at {at(shots[j])}" for _, j, x, y in big) + ".")
    elif big:
        minor.append(f"The light goes from {names[big[0][2]]} back to {names[big[0][3]]} at {at(shots[big[0][1]])}.")
    covered = {}
    for hit in words_on_heads(ours, ours_frames):
        covered.setdefault(hit["words"], []).append(hit["frame"])
    for words, when in covered.items():
        fails.append(f"The words {words!r} lie over someone's head at {when[0] / fps:.1f}s.")
    for t in legibility(ours, ours_frames):
        if t["contrast"] < 1.9:
            fails.append(f"The words {t['words']!r} hardly stand out from the picture (contrast {t['contrast']}).")
        elif t["contrast"] < 2.6:
            minor.append(f"The words {t['words']!r} are faint in places (contrast {t['contrast']}).")
    return {"verdict": "fail" if fails else "pass", "must_fix": fails, "smaller_things": minor, "cuts": cuts, "effects": effects, "subject": main,
            "shots": [{"at": at(s), "shows": k, "light": names[l] if l >= 0 else "unclear", "out_of_place": round(float(o), 2)} for s, (k, _), l, o in zip(shots, kinds, light, strange)]}


def sheet(ref_frames, our_frames, ref, ours, out):
    """Reference above, ours below, at the same moments."""
    n, m = len(ref_frames), len(our_frames)
    fps_a, fps_b = (float(media.Fraction(p["output"]["fps"])) for p in (ref, ours))
    times = sorted({(s["start_frame"] + s["end_frame"]) // 2 for s in ours["shots"]} | {(e["start_frame"] + e["end_frame"]) // 2 for e in ref["effects"] if e["type"] != "letter_flash"})
    cells = []
    for t in times:
        pair = []
        for fr, k in ((ref_frames, round(t * fps_a / fps_b)), (our_frames, t)):
            f = fr[min(k, (n if fr is ref_frames else m) - 1)]
            f = cv2.resize(f, (round(200 * f.shape[1] / f.shape[0]), 200), interpolation=cv2.INTER_AREA)
            pair.append(f)
        w = max(p.shape[1] for p in pair)
        pair = [cv2.copyMakeBorder(p, 0, 6, (w - p.shape[1]) // 2, w - p.shape[1] - (w - p.shape[1]) // 2 + 6, cv2.BORDER_CONSTANT) for p in pair]
        cell = np.vstack(pair)
        cv2.putText(cell, f"{t / fps_b:.2f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(cell)
    files, per = [], max(1, 1900 // cells[0].shape[1])
    for page in range(0, len(cells), per * 3):
        some = cells[page:page + per * 3]
        some += [np.zeros_like(cells[0])] * (-len(some) % per)
        p = Path(out) / f"review_{page // (per * 3) + 1}.jpg"
        cv2.imwrite(str(p), np.vstack([np.hstack(some[i:i + per]) for i in range(0, len(some), per)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
        files.append(str(p))
    return files


def run():
    ap = cli.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", help="the reel that was to be matched")
    ap.add_argument("video", help="the finished edit")
    ap.add_argument("--subject", help="what the reel should be about, if the user said so")
    ap.add_argument("--out", help="folder for the pictures; next to the video if left out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.video).resolve().parent / "review"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reelmatch-") as work:
        cli.log("Watching the reference...")
        ref, ref_frames = watch(a.reference, work)
        cli.log("Watching the edit...")
        ours, our_frames = watch(a.video, work)
        report = judge(ref, ours, our_frames, a.subject)
        files = sheet(ref_frames, our_frames, ref, ours, out)
    vision.release()
    write_json(out / "review.json", report)
    return {**report, "look_at": files, "next": "Open the look_at images. A pass here is only the floor: judge taste, story and faces with your own eyes."}


if __name__ == "__main__":
    cli.main(run)
