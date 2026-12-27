"""Compares a finished edit made of layers with its reference: the same things must happen at the same moment, in the same part of the picture."""
import cv2
import numpy as np

from . import layers, layout, media, scene
from .plan import fps_of


def upheaval(path, frames, long=320):
    """Per frame, where the picture changes abruptly (share of a 9 x 16 or 16 x 9 board of cells)."""
    info = media.probe(path)
    k = long / max(info["width"], info["height"])
    V = np.stack(list(media.read_frames(info, media.even(info["width"] * k), media.even(info["height"] * k), info["fps"], count=frames)))
    H = layout.hard(layout.changes(V)[0])
    return np.stack([cv2.resize(h.astype(np.float32), (12, 12), interpolation=cv2.INTER_AREA) for h in H]), V


def same_moments(ref, ours, reach=1):
    """Share of the reference's abrupt changes that ours also has, there and then (within a frame)."""
    want = ref > .5
    near = ours.copy()
    for d in range(1, reach + 1):
        near[d:] = np.maximum(near[d:], ours[:-d])
        near[:-d] = np.maximum(near[:-d], ours[d:])
    return float((want & (near > .25)).sum() / max(want.sum(), 1)), want


def report(plan, video, proxy, out):
    fps, problems, notes = float(fps_of(plan)), [], []
    info = media.probe(video)
    o = plan["output"]
    if (info["width"], info["height"]) != (o["width"], o["height"]):
        problems.append(f"Size is {info['width']}x{info['height']}, expected {o['width']}x{o['height']}")
    if info["has_audio"] != (o.get("audio", "none") != "none"):
        problems.append("Audio track present" if info["has_audio"] else "The sound is missing")
    ours, V = upheaval(video, None)
    n = len(V)
    if n != plan["frames"]:
        problems.append(f"Video has {n} frames, the plan has {plan['frames']}")
    dark = V.mean((1, 2, 3)) < 5
    timing = None
    if proxy is not None:
        ref, R = upheaval(proxy, None)
        m = min(len(ref), len(ours))
        if len(R) == n:
            score, want = same_moments(ref[:m], ours[:m])
            timing = round(score, 3)
            miss = [t for t in range(m) if want[t].sum() > .25 * want[t].size and ours[max(0, t - 1):t + 2].max(0)[want[t]].mean() < .2]
            for t in miss[:8]:
                notes.append(f"At {t / fps:.2f}s the reference changes sharply and ours hardly does: two pictures there may look alike. Look at it.")
        dark[:m] &= R[:m].mean((1, 2, 3)) >= 8
    if dark.any():
        problems.append(f"Black frames at {np.flatnonzero(dark)[0] / fps:.2f}s")
    for k, w in plan["words"].items():
        if not (w.get("text") or "").strip():
            notes.append(f"Text {k} has no words, so it is not on screen.")
        elif w["text"].lower().split() == (w.get("reference") or "").lower().split():
            notes.append(f"Text {k} repeats the reference's own words.")
    used = {}
    for name, s in plan["slots"].items():
        c = s.get("clip")
        if c and "same_as" not in s:
            used.setdefault((c["path"], round(c["in"], 1)), []).append(name)
    for names in used.values():
        if len(names) > 1:
            notes.append(f"Places {', '.join(names)} show the same moment.")
    return {"passed": not problems, "problems": problems, "notes": notes, "changes_like_the_reference": timing, "places": len(layers.asked(plan)), "clips": len({(s.get("clip") or {}).get("path") for s in plan["slots"].values()} - {None}),
            "account": layers.account(plan), "format": f"{info['width']}x{info['height']} {info['fps']}fps, " + ("with sound" if info["has_audio"] else "no audio")}


def pairs(plan, video, proxy, out):
    """A paired video, and sheets of the moments where most happens, with the names of the places written on them."""
    fps, n = fps_of(plan), plan["frames"]
    size = lambda i: (lambda k: (media.even(i["width"] * k), media.even(i["height"] * k)))(min(560 / i["width"], 640 / i["height"]))
    vi, pi = media.probe(video), media.probe(proxy) if proxy is not None else None
    (w, h), (rw, rh) = size(vi), size(pi) if pi else size(vi)
    tall = max(h, rh)
    shots = sorted({q["first"] for q in layers.asked(plan).values()})
    marks = sorted({min(n - 1, (a + b) // 2) for a, b in zip(shots, [*shots[1:], n])})
    if len(marks) > 48:
        marks = [marks[i] for i in np.unique(np.linspace(0, len(marks) - 1, 48).astype(int))]
    cells, theirs = [], media.read_frames(pi, rw, rh, pi["fps"]) if pi else None
    path = out / "side_by_side.mp4"
    with media.Writer(path, w + rw + 8, tall + 28, fps, draft=True) as sink:
        for i, f in enumerate(media.read_frames(vi, w, h, vi["fps"])):
            canvas = np.full((tall + 28, w + rw + 8, 3), 24, np.uint8)
            r = next(theirs, None) if theirs else None
            if r is not None:
                canvas[28:28 + rh, :rw] = r
            canvas[28:28 + h, rw + 8:] = f
            cv2.putText(canvas, "REFERENCE" if theirs else "", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"OURS {i / float(fps):.2f}s", (rw + 14, 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            sink.write(canvas)
            if i in marks:
                page = canvas.copy()
                spots = {}
                scene.visit(plan, i, (w, h), lambda node, u, m, own: spots.__setitem__(node.get("slot"), (m, own)))
                for s, (m, own) in spots.items():
                    if s and min(own) > 20:
                        x, y = m[0, 2] + rw + 11, m[1, 2] + 28 + 12
                        for ink, thick in (((0, 0, 0), 3), ((120, 255, 255), 1)):
                            cv2.putText(page, s, (int(min(max(x, rw + 10), w + rw - 30)), int(min(max(y, 40), tall + 20))), cv2.FONT_HERSHEY_SIMPLEX, .38, ink, thick, cv2.LINE_AA)
                cells.append(page)
    files, per = [], 3 if w > h else 4
    for k in range(0, len(cells), per * 3):
        page = cells[k:k + per * 3]
        page += [np.full_like(page[0], 24)] * (-len(page) % per)
        page = [cv2.copyMakeBorder(cv2.resize(c, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for c in page]
        p = out / f"side_by_side_{k // (per * 3) + 1}.jpg"
        cv2.imwrite(str(p), np.vstack([np.hstack(page[i:i + per]) for i in range(0, len(page), per)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
        files.append(str(p))
    return str(path), files
