"""Find cuts, classify transitions and measure camera motion on a constant-fps proxy."""
import cv2
import numpy as np

from . import color, media


def scan(info):
    """One pass over a proxy: small colour thumbs, medium greys, sharpness per frame."""
    w = 270 if info["duration"] < 60 else 180
    h = media.even(w * info["height"] / info["width"])
    thumbs, greys, grad = [], [], []
    for f in media.read_frames(info, w, h, info["fps"]):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        greys.append(g)
        thumbs.append(cv2.resize(f, (27, 48), interpolation=cv2.INTER_AREA))
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean()
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean()
        grad.append((gx, gy))
    return {"thumbs": np.stack(thumbs).astype(np.float32), "greys": np.stack(greys), "grad": np.array(grad),
            "fps": float(eval_fps(info["fps"])), "frames": len(greys)}


def eval_fps(text):
    from fractions import Fraction
    return Fraction(text)


def hard_cuts(proxy_path, sig):
    """Candidate cuts as (frame, strength).

    PySceneDetect's adaptive detector compares each frame's change with its neighbours'. In
    fast action the neighbours change a lot too, so weaker peaks also count when the picture
    could be followed right up to that frame and right after it, but not across it, or when one jump towers over
    everything around it.
    """
    from scenedetect import AdaptiveDetector, SceneManager, open_video
    from scenedetect.stats_manager import StatsManager
    stats = StatsManager()
    sm = SceneManager(stats)
    sm.add_detector(AdaptiveDetector(adaptive_threshold=2.8, min_scene_len=1, min_content_val=12.0))
    sm.detect_scenes(open_video(str(proxy_path)))
    n, G, T = sig["frames"], sig["greys"], sig["thumbs"]
    step = np.concatenate([[0], np.abs(np.diff(T, axis=0)).mean((1, 2, 3))])
    strength = lambda k: float((stats.get_metrics(k, ["content_val"])[0] if k < n else 0) or 0)
    found = {}
    for start, _ in sm.get_scene_list()[1:]:
        k = start.frame_num
        if 0 < k < n and step[k] > 2.5:  # in near-black pictures hue is noise, not a change
            found[k] = strength(k)
    for k in range(3, n - 3):
        around = np.median(np.r_[step[k - 3:k], step[k + 1:k + 4]])
        if k in found or step[k] < 9 or step[k] < 1.6 * around or step[k] < step[k - 2:k + 3].max():
            continue
        towers = step[k] > 2 * max(*step[k - 2:k], *step[k + 1:k + 3])
        if similarity(G[k - 1], G[k]) is None and (towers or similarity(G[k - 2], G[k - 1]) and similarity(G[k], G[k + 1])):
            found[k] = strength(k)
    return sorted(found.items())


def cluster(found, gap, step=None):
    """Merge detections closer than `gap` frames, keeping the strongest of each group.

    `step` is each frame's change from the one before. Two jumps with a calm picture between them are two real cuts,
    however close: fast montages use shots of three frames.
    """
    groups = []

    def calm(a, b):
        return step is not None and b - a >= 2 and step[a + 1:b].max() < .4 * min(step[a], step[b])
    for n, score in sorted(found):
        if groups and n - groups[-1][-1][0] <= gap and not calm(groups[-1][-1][0], n):
            groups[-1].append((n, score))
        else:
            groups.append([(n, score)])
    return groups


def gradual(sig, cuts):
    """Dissolves: the middle frame is the average of both ends, and nothing jumps."""
    T, n, fps = sig["thumbs"], sig["frames"], sig["fps"]
    step = np.abs(np.diff(T, axis=0)).mean((1, 2, 3))
    best = []
    for sec in (0.2, 0.33, 0.5, 0.8, 1.2):
        w = max(4, int(round(sec * fps / 4)) * 4)
        if n < 3 * w:
            continue
        i = np.arange(w, n - 2 * w)
        a, b = T[i], T[i + w]
        d = np.abs(b - a).mean((1, 2, 3))
        for k in np.flatnonzero(d > 10):
            s = i[k]
            if any(s - 1 <= c <= s + w + 1 for c in cuts) or step[s:s + w].max() > 0.45 * d[k]:
                continue
            err = max(np.abs(T[s + round(w * q)] - (T[s] * (1 - q) + T[s + w] * q)).mean() for q in (0.25, 0.5, 0.75))
            outside = max(np.abs(T[s] - T[s - w]).mean(), np.abs(T[s + 2 * w] - T[s + w]).mean())
            if err < 0.12 * d[k] and outside < 0.4 * d[k]:
                best.append((d[k] / (1 + err), s, w))
    out = []
    for score, s, w in sorted(best, reverse=True):
        if all(abs(s + w / 2 - o["frame"]) > (w + o["frames"]) / 2 for o in out):
            out.append({"frame": int(s + w // 2), "frames": dissolve_length(step, s, w), "type": "dissolve"})
    return out


def dissolve_length(step, s, w):
    """Count the run of frames that are actually changing around the detected window."""
    level = np.median(step[s:s + w]) * 0.5
    a, b = s + w // 2, s + w // 2
    while a > 0 and step[a - 1] > level:
        a -= 1
    while b < len(step) and step[b] > level:
        b += 1
    return int(min(max(b - a, 2), 2 * w))


def black_dips(sig):
    """Fades through black: a short dark run between two lit pictures."""
    luma = sig["greys"].mean((1, 2))
    dark, n, fps = luma < 8, sig["frames"], sig["fps"]
    out, i = [], 0
    while i < n:
        if not dark[i]:
            i += 1
            continue
        j = i
        while j < n and dark[j]:
            j += 1
        reach = int(fps * 0.8)
        if i > 0 and j < n and j - i < fps:
            # Follow each ramp only while it keeps ramping; a jump is a cut to or from black.
            a, b = i, j
            while a > max(0, i - reach) and .2 < luma[a - 1] - luma[a] < 25:
                a -= 1
            while b < min(n - 1, j + reach) and .2 < luma[b] - luma[b - 1] < 25:
                b += 1
            before, after = luma[max(0, a - 3):i].max(), luma[j:b + 3].max()
            if min(before, after) > 12 and max(i - a, b - j) >= 3:
                side = max(i - a, b - j) + (j - i) / 2
                out.append({"frame": (i + j) // 2, "frames": int(round(2 * side)), "type": "fade_black", "span": (int(a), int(b))})
        i = j
    return out


def flashes(sig):
    """White flashes: a short brightness spike with a different picture on each side."""
    luma, T, fps, n = sig["greys"].mean((1, 2)), sig["thumbs"], sig["fps"], sig["frames"]
    r, out = max(3, round(fps * 0.2)), []
    for k in range(2, n - 2):
        near = luma[max(0, k - r):k + r + 1]
        if luma[k] < 185 or luma[k] < near.max() or (out and k - out[-1]["frame"] <= r):
            continue
        a, b = max(0, k - r), min(n - 1, k + r)
        if luma[k] - max(luma[a], luma[b]) < 45:
            continue
        # Whiteness measured from each side's own level; its centre is where the picture changes.
        idx = np.arange(a, b + 1)
        base = np.where(idx <= k, luma[a], luma[b])
        w = np.clip((luma[idx] - base) / (255 - base), 0, 1)
        frame = int(np.floor((w * (idx + .5)).sum() / w.sum() + .5))
        if np.abs(T[a] - T[b]).mean() > 10:  # same picture both sides = a camera flash, not a cut
            out.append({"frame": frame, "frames": int(max(2, (w > 0.08).sum())), "type": "flash", "span": (int(a), int(b))})
    return out


def similarity(a, b, mask=None):
    """Zoom/pan between two greys as (scale, dx, dy, spread); dx, dy, spread in frame widths."""
    pts = cv2.goodFeaturesToTrack(a, 200, 0.01, 7, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, winSize=(21, 21), maxLevel=3)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.0)
    p, q = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
    if len(p) < 8:
        return None
    M, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if M is None or inl.sum() < max(6, 0.35 * len(p)):
        return None
    h, w = a.shape
    c = np.array([w / 2, h / 2])
    d = M[:, :2] @ c + M[:, 2] - c
    move = np.median(np.linalg.norm(q - p, axis=1))
    return float(np.hypot(M[0, 0], M[1, 0])), float(d[0] / w), float(d[1] / w), float(move / w)


def classify(sig, group, before=0, after=None):
    """Turn a cluster of raw detections into one cut with a transition type. `before` and `after` are the neighbouring cuts."""
    grad, fps, n = sig["grad"], sig["fps"], sig["frames"]
    cut = max(group, key=lambda g: g[1])[0]
    first, last = group[0][0], group[-1][0]
    r = max(2, round(fps * 0.1))
    after = n if after is None else after
    inside_a = slice(max(before, first - 5 * r), max(1, first - r))
    inside_b = slice(min(n - 1, last + r), min(after, last + 5 * r))
    if min(inside_a.stop - inside_a.start, inside_b.stop - inside_b.start) < 3:
        return {"frame": int(cut), "frames": 0, "type": "cut"}  # too short a shot to carry a transition
    sharp = grad.sum(1)
    near = slice(max(0, cut - 2), min(n, cut + 2))
    a_soft = sharp[max(0, cut - 2):cut].mean() / max(np.median(sharp[inside_a]), 1e-3)
    b_soft = sharp[cut:near.stop].mean() / max(np.median(sharp[inside_b]), 1e-3)
    if max(a_soft, b_soft) < 0.72 and min(a_soft, b_soft) < 0.6:
        ratio = lambda s: grad[s, 0].mean() / max(grad[s, 1].mean(), 1e-3)
        change = ratio(near) / max((ratio(inside_a) + ratio(inside_b)) / 2, 1e-3)
        axis = "x" if change < 0.85 else "y" if change > 1.18 else "x"
        soft = [k for k in range(max(0, cut - 2 * r), cut) if sharp[k] < 0.8 * np.median(sharp[inside_a])]
        soft += [k for k in range(cut, min(n, cut + 2 * r)) if sharp[k] < 0.8 * np.median(sharp[inside_b])]
        return {"frame": int(cut), "frames": max(4, len(soft)), "type": "whip", "axis": axis}

    def pace(start):
        """Zoom over four frames, followed frame by frame; None if the picture could not be followed."""
        z = 1.0
        for k in range(start, start + 4):
            m = similarity(sig["greys"][k], sig["greys"][k + 1]) if 0 <= k < n - 1 else None
            if not m:
                return None
            z *= m[0]
        return abs(z - 1)
    # A punch-in rushes at the cut and settles; a camera that zooms throughout is just moving.
    for near, away in ((pace(cut - 5), pace(cut - 14)), (pace(cut), pace(cut + 9))):
        if near is None or away is None or near < .12 or near < 2.5 * away:
            continue
        return {"frame": int(cut), "frames": 10, "type": "zoom"}
    return {"frame": int(cut), "frames": 0, "type": "cut"}


def negatives(sig):
    """Moments when the picture is shown with its colours inverted: [(start, end)]."""
    T = sig["thumbs"].mean(3).reshape(sig["frames"], -1)
    T = T - T.mean(1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    flips = [k for k in range(1, len(T)) if (T[k] * T[k - 1]).sum() < -.8]
    return [(a, b) for a, b in zip(flips[::2], flips[1::2]) if b - a <= sig["fps"] / 2]


def find_transitions(proxy_path, sig, fake=None):
    """Every change of picture, in order, as {frame, frames, type}. `fake(frame)` can veto a jump that is only an effect."""
    fps, n = sig["fps"], sig["frames"]
    gap = max(3, round(fps * 0.1))
    flips = {k for pair in negatives(sig) for k in pair}
    dips = black_dips(sig) + [f for f in flashes(sig) if not any(abs(f["frame"] - k) <= 3 for k in flips)]
    raw = [c for c in hard_cuts(proxy_path, sig) if 0 < c[0] < n and c[0] not in flips
           and all(not d["span"][0] - 2 <= c[0] <= d["span"][1] + 1 for d in dips) and not (fake and fake(c[0]))]
    step = np.concatenate([[0], np.abs(np.diff(sig["thumbs"], axis=0)).mean((1, 2, 3))])
    groups = cluster(raw, gap, step)
    marks = [0] + [max(g, key=lambda x: x[1])[0] for g in groups] + [n]
    cuts = [classify(sig, g, marks[i], marks[i + 2]) for i, g in enumerate(groups)]
    soft = [d for d in gradual(sig, [c["frame"] for c in cuts])
            if all(abs(d["frame"] - x["frame"]) > (d["frames"] + x["frames"]) / 2 + 2 for x in dips)]
    out = []
    for c in sorted(cuts + soft + dips, key=lambda c: c["frame"]):
        c.pop("span", None)
        if 1 < c["frame"] < n - 1 and (not out or c["frame"] - out[-1]["frame"] >= 2):
            out.append(c)
    return out


def shot_motion(sig, a, b, mask=None):
    """Camera move across frames a..b, sampled about six times a second."""
    fps, G = sig["fps"], sig["greys"]
    margin = 1 if b - a > 8 else 0
    a, b = a + margin, b - 1 - margin
    step = max(1, round(fps / 6))
    marks = list(range(a, b + 1, step))
    if len(marks) < 2:
        return {"label": "static", "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0, "energy": 0.0}
    zoom, dx, dy, energy, seen = 1.0, 0.0, 0.0, [], 0
    for i, j in zip(marks, marks[1:]):
        m = similarity(G[i], G[j], mask)
        if m:
            zoom, dx, dy, seen = zoom * m[0], dx + m[1], dy + m[2], seen + 1
            energy.append(m[3])
    span = (marks[-1] - marks[0]) / fps
    if seen:  # extend to steps that could not be tracked, and to the full shot
        k = (b - a) / max(1, seen * step)
        zoom, dx, dy = zoom ** k, dx * k, dy * k
    rate = lambda v: v / max(span, 0.2)
    label = "static"
    if abs(zoom - 1) > 0.025 and abs(rate(zoom - 1)) > 0.012:
        label = "push_in" if zoom > 1 else "pull_out"
    if max(abs(rate(dx)), abs(rate(dy))) > 0.06 and max(abs(dx), abs(dy)) > 1.2 * abs(zoom - 1):
        # The picture slides opposite to the camera.
        label = ("pan_right" if dx < 0 else "pan_left") if abs(dx) > abs(dy) else ("tilt_down" if dy < 0 else "tilt_up")
    per_sec = float(np.mean(energy)) * fps / step if energy else 0.0
    return {"label": label, "zoom": round(zoom, 4), "pan_x": round(dx, 4), "pan_y": round(dy, 4),
            "energy": round(per_sec, 4)}


def shot_look(sig, a, b):
    take = np.linspace(a, max(a, b - 1), min(8, b - a)).astype(int)
    return color.look([sig["thumbs"][k].astype(np.uint8) for k in take])
