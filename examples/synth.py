"""Synthetic footage: painted scenes with known cuts, beats, text and defects.

Nothing here is filmed or downloaded, so the repository carries nobody's footage.
"""
import sys
import wave
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rm_core import media, text  # noqa: E402

SKIES = {"sunset": ((60, 40, 90), (70, 150, 250)), "day": ((210, 150, 70), (245, 225, 190)),
         "night": ((40, 18, 12), (90, 50, 40)), "mist": ((170, 165, 150), (215, 215, 210)),
         "dawn": ((150, 90, 100), (190, 180, 250))}  # BGR top, BGR bottom


class Scene:
    """A large painted still that a virtual camera moves across, plus one moving subject."""

    def __init__(self, kind, sky="day", seed=0, size=(1500, 2000)):
        self.w, self.h = size
        rng = np.random.default_rng(seed)
        top, bottom = (np.array(c, np.float32) for c in SKIES[sky])
        k = np.linspace(0, 1, self.h, dtype=np.float32)[:, None, None]
        im = np.repeat(top * (1 - k) + bottom * k, self.w, 1)
        im = np.ascontiguousarray(im)
        getattr(self, kind)(im, rng, 0.35 if sky == "night" else 1.0)
        grain = cv2.resize(rng.normal(0, 1, (self.h // 3, self.w // 3)).astype(np.float32), (self.w, self.h))
        self.im = np.clip(im + grain[..., None] * 5, 0, 255).astype(np.uint8)
        self.subject = tuple(int(v) for v in rng.integers(60, 250, 3))
        self.phase = rng.uniform(0, 6)

    def ridge(self, rng, base, amp):
        x = np.linspace(0, 1, self.w)
        y = sum(amp / f * np.sin(2 * np.pi * (f * x * rng.uniform(.8, 1.6) + rng.uniform())) for f in (1, 2, 4, 9, 17))
        return np.clip(base + y, 0, self.h).astype(int)

    def layer(self, im, ys, colour):
        pts = np.vstack([np.c_[np.arange(self.w), ys], [self.w, self.h], [0, self.h]])
        cv2.fillPoly(im, [pts.astype(np.int32)], tuple(float(c) for c in colour), cv2.LINE_AA)

    def hills(self, im, rng, lit):
        cv2.circle(im, (int(self.w * rng.uniform(.3, .7)), int(self.h * .32)), 130, (190 * lit + 40, 235 * lit + 20, 255), -1, cv2.LINE_AA)
        for i, c in enumerate([(120, 110, 90), (90, 110, 70), (50, 90, 50), (30, 55, 35)]):
            self.layer(im, self.ridge(rng, self.h * (.48 + .12 * i), 90), np.array(c) * lit)
        for _ in range(90):
            x, y = rng.integers(0, self.w), int(self.h * rng.uniform(.82, .99))
            cv2.fillConvexPoly(im, np.array([[x - 26, y], [x + 26, y], [x, y - 95]]), tuple(np.array((35., 80., 45.)) * lit), cv2.LINE_AA)

    def city(self, im, rng, lit):
        for depth in range(3):
            x = -40
            while x < self.w:
                bw, bh = int(rng.integers(90, 210)), int(self.h * rng.uniform(.25, .62) * (.75 + .2 * depth))
                col = np.array((95, 85, 80)) * (1.3 - .35 * depth) * (0.45 + 0.55 * lit)
                cv2.rectangle(im, (x, self.h - bh), (x + bw, self.h), tuple(col), -1)
                for wy in range(self.h - bh + 30, self.h - 20, 52):
                    for wx in range(x + 14, x + bw - 24, 38):
                        on = rng.random() < .5
                        cv2.rectangle(im, (wx, wy), (wx + 18, wy + 28), (120., 215., 255.) if on else tuple(col * .7), -1)
                x += bw + int(rng.integers(4, 30))

    def sea(self, im, rng, lit):
        y0 = int(self.h * .45)
        im[y0:] = np.array((150, 105, 40), np.float32) * lit
        for _ in range(900):
            y = int(rng.uniform(y0 + 4, self.h))
            d = (y - y0) / (self.h - y0)
            x, n = rng.integers(0, self.w), int(20 + 130 * d)
            cv2.line(im, (x, y), (x + n, y), tuple(np.array((235., 215., 170.)) * (0.5 + 0.5 * lit) * rng.uniform(.6, 1)), 1 + int(5 * d), cv2.LINE_AA)

    def market(self, im, rng, lit):
        for r in range(11):
            for c in range(7):
                col = tuple(np.array(rng.integers(40, 250, 3), float) * lit)
                x, y = c * 230 + int(rng.integers(0, 40)), 260 + r * 165
                cv2.rectangle(im, (x, y), (x + 170, y + 120), col, -1)
                cv2.circle(im, (x + 85, y + 60), 38, tuple(255 - np.array(col)), -1, cv2.LINE_AA)

    def frame(self, u, w, h, zoom=(1.0, 1.0), pan=(0.0, 0.0), shake=0.0, t=0.0, rng=None):
        """Camera at progress u (0..1). zoom: start/end; pan: total slide in frame widths."""
        z = zoom[0] * (zoom[1] / zoom[0]) ** u
        cover = 1.18 * max(w / self.w, h / self.h) * z
        cx = self.w / 2 + (u - .5) * pan[0] * w / cover
        cy = self.h / 2 + (u - .5) * pan[1] * w / cover
        if shake:
            cx += rng.normal(0, shake) * w / cover
            cy += rng.normal(0, shake) * w / cover
        M = np.float32([[cover, 0, w / 2 - cx * cover], [0, cover, h / 2 - cy * cover]])
        out = cv2.warpAffine(self.im, M, (w, h), flags=cv2.INTER_AREA if cover < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if self.subject is None:  # an empty scene
            return out
        r = int(.045 * w)
        p = (int(w * (.5 + .22 * np.sin(1.6 * t + self.phase))), int(h * (.62 + .03 * np.cos(2.1 * t))))
        cv2.circle(out, p, r, self.subject, -1, cv2.LINE_AA)
        cv2.circle(out, p, r, (250, 250, 250), max(1, r // 8), cv2.LINE_AA)
        return out


def click_track(path, bpm, seconds, offset=0.0, rate=44100):
    """Short decaying clicks on every beat, over a quiet pad."""
    t = np.arange(int(seconds * rate)) / rate
    y = 0.02 * np.sin(2 * np.pi * 110 * t)
    k = 0
    while (at := offset + k * 60 / bpm) < seconds:
        i = int(at * rate)
        d = np.arange(min(int(.06 * rate), len(y) - i)) / rate
        y[i:i + len(d)] += (0.8 if k % 4 == 0 else 0.55) * np.exp(-d * 70) * np.sin(2 * np.pi * (180 if k % 2 == 0 else 1400) * d)
        k += 1
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.clip(y, -1, 1) * 32000).astype(np.int16).tobytes())


def make_reel(path, shots, size=(540, 960), fps=30, texts=(), bpm=None, workdir=None):
    """Edit scenes into a reel with exactly known cuts.

    shots: [{scene, frames, zoom, pan, enter: (type, frames)}]. Returns the cut frames.
    """
    from rm_core import render
    w, h = size
    cuts = list(np.cumsum([s["frames"] for s in shots])[:-1])
    total = sum(s["frames"] for s in shots)
    wav = None
    if bpm:
        wav = Path(workdir or Path(path).parent) / (Path(path).stem + "_click.wav")
        click_track(wav, bpm, total / float(Fraction(fps)))

    def paint(i, k):
        s = shots[i]
        return s["scene"].frame((k + .5) / s["frames"], w, h, s.get("zoom", (1, 1)), s.get("pan", (0, 0)), t=k / float(Fraction(fps)))
    arts = [(t, text.draw(t, w, h)) for t in texts]
    enter = [s.get("enter", ("cut", 0)) for s in shots] + [("cut", 0)]
    with media.Writer(path, w, h, fps, wav=wav) as out:
        n = 0
        for i, s in enumerate(shots):
            for k in range(s["frames"]):
                f = paint(i, k)
                for (kind, d), at, other, ok in ((enter[i], k, i - 1, i > 0), (enter[i + 1], k - s["frames"], i + 1, True)):
                    if kind != "cut" and ok and -d / 2 <= at < d / 2:
                        partner = None
                        if kind == "dissolve":
                            partner = paint(other, shots[other]["frames"] + at if other < i else at)
                        f = render.transition(f, partner, kind, at, d, {"axis": "x"})
                f = np.array(f)
                for t, art in arts:
                    if t["start_frame"] <= n < t["end_frame"]:
                        text.composite(f, art)
                out.write(f)
                n += 1
    if wav:
        wav.unlink()
    return [int(c) for c in cuts]


def make_clip(path, scene, seconds, size, fps, zoom=(1, 1), pan=(0, 0), shake=0.0, blur=0.0, gain=1.0, tone=False, seed=0,
              rotate=False, hdr=False):
    """One "camera" clip, optionally spoiled: shaky, out of focus, blown out, sideways, HDR."""
    rng = np.random.default_rng(seed)
    w, h = size
    n = round(seconds * float(Fraction(fps)))
    path = Path(path)
    raw = path.with_name("tmp_" + path.stem + ".mp4") if rotate or hdr else path
    wav = path.with_suffix(".wav") if tone else None
    if tone:
        t = np.arange(int(seconds * 44100)) / 44100
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(44100)
            f.writeframes((np.sin(2 * np.pi * 330 * t) * 6000).astype(np.int16).tobytes())
    with media.Writer(raw, w, h, fps, wav=wav, draft=True) as out:
        for k in range(n):
            shown = (h, w) if rotate else (w, h)
            f = scene.frame((k + .5) / n, *shown, zoom, pan, shake, k / float(Fraction(fps)), rng)
            if rotate:  # stored lying down; the flag tells players to stand it back up
                f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
            if blur:
                f = cv2.GaussianBlur(f, (0, 0), blur * w / 540)
            if gain != 1:
                f = cv2.convertScaleAbs(f, alpha=gain)
            out.write(f)
    if wav:
        wav.unlink()
    if rotate:  # sideways pixels plus a rotation flag, the way phones store portrait video
        media.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", raw, "-c", "copy", path])
    elif hdr:  # tag as HLG BT.2020 10-bit; the levels are approximate, the plumbing is what matters
        media.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
                   "-vf", "scale=out_color_matrix=bt2020,format=yuv420p10le,"
                   "setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67", "-colorspace", "bt2020nc", "-color_primaries", "bt2020",
                   "-color_trc", "arib-std-b67", "-an", path])
    if raw != path:
        raw.unlink()
    return path


def caption(id, words, start, end, y=0.3, size=0.05, **style):
    return {"id": id, "text": words, "start_frame": start, "end_frame": end, "x": 0.5, "y": y, "size": size, "font": "bold",
            "align": "center", "color": "#ffffff", "box": None, "outline": False, "shadow": True, "fade_frames": 0, **style}
