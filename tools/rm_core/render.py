"""Turn a filled edit plan into a video file, frame by frame."""
import math
import wave
from pathlib import Path

import cv2
import numpy as np

from . import cli, color, media, stage, text
from .plan import fps_of, layered, total_frames, write_json


def transition(frame, partner, kind, at, length, options=None):
    """Apply a transition to one frame. `at` counts frames from the cut (negative = before it)."""
    half = length / 2
    s = max(0.0, 1 - abs(at + .5) / half)  # 0 at the edges, near 1 at the cut
    h, w = frame.shape[:2]
    if kind == "dissolve" and partner is not None:
        mix = (at + half + .5) / length
        mine = 1 - mix if at < 0 else mix
        return cv2.addWeighted(frame, mine, partner, 1 - mine, 0)
    if kind == "flash":
        return cv2.addWeighted(frame, 1 - s, np.full_like(frame, 255), s, 0)
    if kind == "fade_black":
        return cv2.convertScaleAbs(frame, alpha=1 - min(1.0, 1.3 * s))
    if kind == "whip":
        vertical = (options or {}).get("axis") == "y"
        k = max(1, int(s * 0.3 * (h if vertical else w))) | 1
        slide = int(s * s * 0.25 * (h if vertical else w)) * (-1 if at < 0 else 1)
        M = np.float32([[1, 0, 0 if vertical else slide], [0, 1, slide if vertical else 0]])
        moved = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        return cv2.blur(moved, (1, k) if vertical else (k, 1), borderType=cv2.BORDER_REFLECT)
    if kind == "zoom":
        z = 1 + 0.45 * s * s
        return zoomed(frame, z, w, h)
    return frame


def zoomed(frame, z, w, h):
    """Centre crop of `frame` magnified by z relative to a plain fit, sub-pixel smooth."""
    fh, fw = frame.shape[:2]
    k = max(w / fw, h / fh) * z
    if (fw, fh) == (w, h) and abs(z - 1) < 1e-6:
        return frame
    M = np.float32([[k, 0, w / 2 - k * fw / 2], [0, k, h / 2 - k * fh / 2]])
    return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Shot:
    """Decodes one plan shot: graded, cropped to fill, with its zoom move applied."""

    def __init__(self, shot, plan, pre, post, workdir):
        self.shot, self.pre = shot, pre
        c, out = shot["clip"], plan["output"]
        self.W, self.H = out["width"], out["height"]
        self.n = shot["end_frame"] - shot["start_frame"]
        fps = fps_of(plan)
        speed = c.get("speed", 1.0)
        info = media.probe(c["path"])
        self.zoom = c.get("zoom", [1.0, 1.0])
        big = max(1.0, *self.zoom)
        cw, ch = media.even(self.W * big), media.even(self.H * big)
        k = max(cw / info["width"], ch / info["height"])
        tight = max(1.0, c.get("crop", 1.0))  # closer than needed to fill the frame, so the framing has room to move
        fw, fh = min(1.0, cw / (info["width"] * k)) / tight, min(1.0, ch / (info["height"] * k)) / tight
        crop = (min(max(c.get("focus_x", .5) - fw / 2, 0), 1 - fw), min(max(c.get("focus_y", .5) - fh / 2, 0), 1 - fh), fw, fh)
        self.upscale = k * tight
        lead = pre * speed / float(fps)
        start = c["in"] - lead
        self.hold = 0
        if start < 0:  # not enough footage before the in-point: hold the first frame
            self.hold = min(pre, math.ceil(-start * float(fps) / speed))
            start = c["in"] - (pre - self.hold) * speed / float(fps)
        lut = self.grade(info, plan, workdir, crop)
        self.count = pre - self.hold + self.n + post
        self.frames = self._run(media.ahead(media.read_frames(info, cw, ch, fps, start=max(0.0, start), count=self.count, speed=speed,
                                                  crop=crop, lut=lut, workdir=workdir)))

    def grade(self, info, plan, workdir, crop):
        g = plan.get("grade") or {}
        c = self.shot["clip"]
        strength = c.get("grade_strength", g.get("strength", 0))
        if not strength or not g.get("target"):
            return None
        secs = self.n / float(fps_of(plan)) * c.get("speed", 1.0)
        sample = list(media.read_frames(info, 54, 96, 4, start=c["in"], count=max(2, round(secs * 4)), crop=crop, workdir=workdir))
        name = f"shot_{self.shot['id']}.cube"
        color.write_cube(Path(workdir) / name, color.match_lut(color.look(sample), g["target"], strength))
        return name

    def _run(self, source):
        k = -self.pre
        for f in source:
            repeat = self.hold + 1 if k == -self.pre else 1
            for _ in range(repeat):
                u = min(max((k + .5) / self.n, 0), 1)
                z = self.zoom[0] * (self.zoom[1] / self.zoom[0]) ** u
                yield zoomed(f, z, self.W, self.H)
                k += 1

    def take(self, n):
        return [np.array(next(self.frames)) for _ in range(n)]


def render(plan, out_path, workdir, draft=False):
    """Render the plan. Returns warnings worth telling the user about."""
    out = plan["output"]
    W, H, fps = out["width"], out["height"], fps_of(plan)
    shots, warnings = plan["shots"], []
    for s in shots:
        if not s.get("clip"):
            raise cli.ToolError(f"Shot {s['id']} has no clip yet", "Run assemble to fill it.")
        if not Path(s["clip"]["path"]).exists():
            raise cli.ToolError(f"Clip is missing: {s['clip']['path']}", "Was the footage moved? Index the folder again.")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if plan.get("effects"):
        cli.log("  setting the effects on your footage...")
        warnings += stage.prepare(plan, workdir)

    def opening(i):
        """The finished first frame of a shot, for effects that announce it."""
        ahead = Shot(shots[i], plan, 0, 0, workdir)
        f = np.array(next(ahead.frames))
        ahead.frames.close()
        return f
    show = stage.Stage(plan, opening) if plan.get("effects") else None
    arts = []
    for t in plan["texts"]:
        if t["text"].strip():
            arts.append((t, text.draw(t, W, H)))
            if missing := text.undrawable(t):
                warnings.append(f"Text {t['id']}: the font cannot draw {' '.join(missing)}. Reword it, or use the bold font for Hindi.")
        else:
            warnings.append(f"Text {t['id']} has no words yet, so it was left out.")
    lengths = [s["transition_in"].get("frames", 0) if s["transition_in"]["type"] != "cut" and i else 0 for i, s in enumerate(shots)]
    kinds = [s["transition_in"]["type"] for s in shots]
    for i in range(1, len(shots)):  # a transition may not eat more than the shots around it
        room = 2 * min(s["end_frame"] - s["start_frame"] for s in shots[i - 1:i + 1])
        lengths[i] = min(lengths[i], room, int(2 * float(fps)))
    lengths.append(0)
    kinds.append("cut")
    handle = lambda i: math.ceil(lengths[i] / 2) if kinds[i] == "dissolve" else 0
    wav = None
    if out.get("audio") == "clips":
        wav = workdir / "clips.wav"
        clip_audio(plan, wav)
    n, tail, soft = 0, [], []
    current, lead = Shot(shots[0], plan, 0, handle(1), workdir), []
    with media.Writer(out_path, W, H, fps, wav=wav, draft=draft) as sink:
        for i, s in enumerate(shots):
            if current.upscale > 1.9:
                soft.append(f"{s['id']} ({current.upscale:.1f}x)")
            upcoming, next_lead, next_h = None, [], handle(i + 1)
            for k in range(current.n):
                f = next(current.frames)
                for j, at in ((i, k), (i + 1, k - current.n)):
                    d = lengths[j]
                    if not d or not -d / 2 <= at < d / 2:
                        continue
                    partner = None
                    if kinds[j] == "dissolve":
                        if j == i:
                            partner = tail[at] if at < len(tail) else None
                        else:
                            if upcoming is None:
                                upcoming = Shot(shots[j], plan, next_h, handle(j + 1), workdir)
                                next_lead = upcoming.take(next_h)
                            partner = next_lead[next_h + at]
                    f = transition(f, partner, kinds[j], at, d, shots[j]["transition_in"])
                f = np.array(f)
                if show:
                    f = show.draw(n, f)
                for t, art in arts:
                    if t["start_frame"] <= n < t["end_frame"]:
                        fade, o = t.get("fade_frames", 0), 1.0
                        if fade:
                            o = min(1.0, (n - t["start_frame"] + 1) / (fade + 1), (t["end_frame"] - n) / (fade + 1))
                        text.composite(f, art, o)
                sink.write(f)
                n += 1
            tail = current.take(next_h)
            current.frames.close()
            if i + 1 < len(shots):
                current = upcoming or Shot(shots[i + 1], plan, 0, handle(i + 2), workdir)
            cli.log(f"  shot {i + 1}/{len(shots)}")
    if soft:
        warnings.append("Low-resolution footage is enlarged in shots " + ", ".join(soft) + "; it may look soft.")
    if n != total_frames(plan):
        raise cli.ToolError(f"Rendered {n} frames, expected {total_frames(plan)}")
    return warnings


def clip_audio(plan, wav, rate=48000):
    """The clips' own sound, cut in step with the picture. Never any added music."""
    fps = float(fps_of(plan))
    mix = np.zeros((round(total_frames(plan) / fps * rate), 2), np.float32)
    ramp = int(0.008 * rate)
    for s in plan["shots"]:
        c = s["clip"]
        if not media.probe(c["path"])["has_audio"]:
            continue
        a, b = round(s["start_frame"] / fps * rate), round(s["end_frame"] / fps * rate)
        speed = c.get("speed", 1.0)
        piece = media.read_audio(c["path"], c["in"], (b - a) / rate * speed, rate, 2, speed)[:b - a].copy()
        k = min(ramp, len(piece) // 2)
        if k:
            piece[:k] *= np.linspace(0, 1, k)[:, None]
            piece[-k:] *= np.linspace(1, 0, k)[:, None]
        mix[a:a + len(piece)] = piece
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes())


def render_version(project, n, plan, draft=False):
    """Render edits/vN/reel.mp4 and make it the current version."""
    d = project.edits / f"v{n}"
    partial = d / "rendering.mp4"
    if layered(plan):
        from . import layers
        warnings = layers.render(plan, partial, d / "work", draft)
    else:
        warnings = render(plan, partial, d / "work", draft)
    partial.replace(d / "reel.mp4")
    import shutil
    shutil.rmtree(d / "work", ignore_errors=True)
    write_json(d / "edit_plan.json", plan)
    project.set_current(n)
    return str(d / "reel.mp4"), warnings
