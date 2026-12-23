"""Measure the user's clips and pick the best moment for each slot of a pattern."""
import threading

import cv2
import numpy as np

from . import detect, media

_local = threading.local()
RATE = 6  # measurements per second of footage


def faces(grey):
    if not hasattr(_local, "net"):  # the detector keeps state, so each thread needs its own
        _local.net = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    h, w = grey.shape
    found, _, weights = _local.net.detectMultiScale3(grey, 1.15, 6, minSize=(int(.06 * w) + 8,) * 2, outputRejectLevels=True)
    found = [f for f, s in zip(found, weights) if s > 3]
    if not found:
        return 0.0, 0.5, 0.5
    x, y, fw, fh = max(found, key=lambda f: f[2] * f[3])
    return fw * fh / (w * h), (x + fw / 2) / w, (y + fh / 2) / h


def measure(info):
    """Per-sample tracks for one clip. HDR is converted first so scores are comparable."""
    long = 384
    k = long / max(info["width"], info["height"])
    w, h = media.even(info["width"] * k), media.even(info["height"] * k)
    tr = {key: [] for key in ("sharp", "light", "dx", "dy", "scale", "energy", "face", "fx", "fy", "change", "bright", "warm")}
    prev = None
    fx = fy = .5
    face = 0.0
    for i, f in enumerate(media.read_frames(info, w, h, RATE)):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        # Blur first so sensor noise does not read as detail.
        tr["sharp"].append(float(cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0), cv2.CV_32F).var()))
        mean = g.mean() / 255
        clipped = float((g > 250).mean() + (g < 6).mean())
        tr["light"].append(float(np.clip(1 - max(0, .22 - mean) * 4 - max(0, mean - .72) * 4 - max(0, clipped - .06) * 2.5, 0, 1)))
        tr["bright"].append(float(mean))
        tr["warm"].append(float((f[..., 2].mean() - f[..., 0].mean()) / 255))
        if i % 3 == 0:
            face, fx, fy = faces(g)
        tr["face"].append(float(face)), tr["fx"].append(float(fx)), tr["fy"].append(float(fy))
        small = cv2.resize(f, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        m = detect.similarity(prev[0], g) if prev is not None else None
        tr["change"].append(float(np.abs(small - prev[1]).mean()) if prev is not None else 0.0)
        tr["scale"].append(m[0] if m else 1.0), tr["dx"].append(m[1] if m else 0.0), tr["dy"].append(m[2] if m else 0.0)
        tr["energy"].append(m[3] * RATE if m else 0.0)
        prev = (g, small)
    t = {k: np.array(v) for k, v in tr.items()}
    v = np.stack([t["dx"], t["dy"]], 1)
    jerk = np.zeros(len(v))
    if len(v) > 3:  # shake = movement that keeps changing direction, unlike a steady pan
        jerk[1:-1] = np.linalg.norm(v[1:-1] - (v[:-2] + v[2:]) / 2, axis=1)
        jerk = np.convolve(jerk, np.ones(3) / 3, "same")
    # A sudden, untrackable change is a cut inside the clip itself.
    med = np.median(t["change"]) if len(t["change"]) else 0
    t["cut"] = ((t["change"] > max(22, 5 * med)) & (t["energy"] == 0)).astype(float)
    t["sharp"] = np.clip((np.log10(t["sharp"] + 1) - 0.9) / 1.6, 0, 1)
    t["steady"] = 1 - np.clip((jerk - .002) / .014, 0, 1)
    t["quality"] = (.45 * t["sharp"] + .25 * t["light"] + .3 * t["steady"]) * np.clip(t["sharp"] / .25, .25, 1) \
        * np.clip(t["light"] / .4, .25, 1) * np.clip(t["steady"] / .3, .4, 1) + .06 * np.clip(t["face"] * 20, 0, 1)
    return {k: [round(float(x), 4) for x in v] for k, v in t.items()}


def windows(clip, length, step=1 / RATE):
    """Average the tracks over every possible window of `length` seconds."""
    t = {k: np.array(v) for k, v in clip["tracks"].items()}
    n = len(t["quality"])
    size = max(1, int(np.ceil(length * RATE)))
    dur = clip["duration"]
    if length > dur or n < size:
        return None
    guard = min(.3, max(0, (dur - length) / 4))  # hands wobble as recording starts and stops
    i = np.arange(0, n - size + 1)
    starts = i / RATE
    ok = (starts >= guard - 1e-6) & (starts + length <= dur - guard + 1e-6)
    if not ok.any():
        starts, i, ok = np.array([max(0.0, (dur - length) / 2)]), np.array([0]), np.array([True])
    i, starts = i[ok], starts[ok]
    view = lambda k: np.lib.stride_tricks.sliding_window_view(t[k], size)[i]
    inner = view("cut")[:, 1:]
    clean = ~inner.any(1) if inner.shape[1] else np.ones(len(i), bool)
    if not clean.any():
        return None
    out = {"start": starts, "quality": .6 * view("quality").mean(1) + .4 * view("quality").min(1),
           "energy": view("energy").mean(1), "face": view("face").mean(1), "fx": np.median(view("fx"), 1), "fy": np.median(view("fy"), 1),
           "dx": view("dx").sum(1), "dy": view("dy").sum(1), "zoom": view("scale").prod(1), "bright": view("bright").mean(1)}
    return {k: v[clean] for k, v in out.items()}


def candidates(clip, length=1.5, most=6):
    """The best separate moments of a clip, for Claude to look at."""
    w = windows(clip, min(length, clip["duration"]))
    if w is None:
        return []
    out = []
    for i in np.argsort(-w["quality"]):
        s = float(w["start"][i])
        if all(abs(s - o["in"]) >= length for o in out):
            out.append({"in": round(s, 3), "length": round(min(length, clip["duration"]), 3), "quality": round(float(w["quality"][i]), 3),
                        "motion": round(float(w["energy"][i]), 3), "face": bool(w["face"][i] > .004)})
        if len(out) == most:
            break
    return out


def score(w, shot):
    """How well each window suits a reference shot: quality first, then similar movement."""
    m = shot["motion"]
    like = np.exp(-np.abs(np.log((w["energy"] + .05) / (m["energy"] + .05))))
    s = w["quality"] + .22 * like
    if m["label"] in ("pan_left", "pan_right"):
        s = s + .12 * ((w["dx"] * m["pan_x"] > 0) & (np.abs(w["dx"]) > .05))
    if m["label"] in ("tilt_up", "tilt_down"):
        s = s + .12 * ((w["dy"] * m["pan_y"] > 0) & (np.abs(w["dy"]) > .05))
    if m["label"] in ("push_in", "pull_out"):
        s = s + .12 * (((w["zoom"] - 1) * (m["zoom"] - 1) > 0) & (np.abs(w["zoom"] - 1) > .02))
    if shot.get("look"):
        s = s - .15 * np.abs(w["bright"] - shot["look"]["lab_mean"][0] / 100)
    return s


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def options(plan, clips, index, avoid=(), most=4, allow_reuse=False):
    """Ranked placements for shot `index`, given what the other shots already use."""
    fps = float(media.Fraction(plan["output"]["fps"]))
    shot = plan["shots"][index]
    length = (shot["end_frame"] - shot["start_frame"]) / fps
    used = {}
    for j, s in enumerate(plan["shots"]):
        c = s.get("clip")
        if c and j != index:
            span = (s["end_frame"] - s["start_frame"]) / fps * c.get("speed", 1.0)
            used.setdefault(c["path"], []).append((j, c["in"], c["in"] + span))
    found = []
    for clip in clips:
        speed, need = 1.0, length
        if clip["duration"] < length:
            speed = max(.5, clip["duration"] / length * .98)  # too short: slow it down, to half speed at most
            need = min(length * speed, clip["duration"])
        w = windows(clip, need)
        if w is None:
            continue
        out = plan["output"]
        blow_up = max(out["width"] / clip["width"], out["height"] / clip["height"])  # soft once cropped to vertical
        s = score(w, shot) - .12 * min(2.5, max(0, blow_up - 1.5)) - (.25 if speed < 1 else 0) - (.5 if length * speed > clip["duration"] + 1e-3 else 0)
        mine = used.get(clip["path"], [])
        s = s - .25 * len(mine) - (.45 if any(abs(j - index) == 1 for j, _, _ in mine) else 0)
        ends = w["start"] + need
        for _, a, b in mine + [(None, x["in"], x["in"] + need) for x in avoid if x["path"] == clip["path"]]:
            clash = np.minimum(ends, b) - np.maximum(w["start"], a) > -.15
            s = np.where(clash, s - 1.5 if allow_reuse else -np.inf, s)
        for i in np.argsort(-s)[:40]:
            if not np.isfinite(s[i]):
                break
            a = float(w["start"][i])
            if all(o["path"] != clip["path"] or overlap(a, a + need, o["in"], o["in"] + need) < .3 * need for o in found if o["path"] == clip["path"]):
                found.append({"path": clip["path"], "in": round(a, 4), "speed": round(speed, 4), "score": round(float(s[i]), 3),
                              "quality": round(float(w["quality"][i]), 3), "zoom_seen": float(w["zoom"][i]),
                              "face": bool(w["face"][i] > .004), "fx": float(w["fx"][i]), "fy": float(w["fy"][i])})
    found.sort(key=lambda o: -o["score"])
    return found[:most]


def place(shot, option):
    """Write an option into a shot, adding the reference's zoom move if the footage lacks it."""
    m, zoom = shot["motion"], [1.0, 1.0]
    if m["label"] in ("push_in", "pull_out"):
        want = min(1.25, max(m["zoom"], 1 / m["zoom"]))
        have = option["zoom_seen"] if m["label"] == "push_in" else 1 / option["zoom_seen"]
        extra = round(min(1.25, max(1.0, want / max(have, 1.0))), 4)
        zoom = [1.0, extra] if m["label"] == "push_in" else [extra, 1.0]
    shot["clip"] = {"path": option["path"], "in": option["in"], "speed": option["speed"], "zoom": zoom,
                    "focus_x": round(option["fx"], 3) if option["face"] else .5,
                    "focus_y": round(option["fy"], 3) if option["face"] else .5,
                    "score": option["score"], "quality": option["quality"]}


def fill(plan, clips):
    """Fill every empty shot. The opening shot chooses first, then the longest."""
    warnings = []
    order = sorted((i for i, s in enumerate(plan["shots"]) if not s.get("clip")),
                   key=lambda i: (i != 0, -(plan["shots"][i]["end_frame"] - plan["shots"][i]["start_frame"])))
    for i in order:
        found = options(plan, clips, i)
        if not found:
            found = options(plan, clips, i, allow_reuse=True)
            if found:
                warnings.append(f"Shot {plan['shots'][i]['id']} reuses footage: there is not enough of it for every shot.")
        if not found:
            raise media.ToolError(f"No clip can fill shot {plan['shots'][i]['id']}", "Add more or longer clips.")
        place(plan["shots"][i], found[0])
        if found[0]["speed"] < 1:
            warnings.append(f"Shot {plan['shots'][i]['id']} is slowed to {found[0]['speed']:.0%} because its clip is short.")
        if found[0]["quality"] < .3:
            warnings.append(f"Shot {plan['shots'][i]['id']} uses weak footage (dark, blurry or shaky); nothing better was free.")
    return warnings
