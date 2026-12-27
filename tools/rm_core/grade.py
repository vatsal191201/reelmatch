"""Colour as its own step: measure how a reference is graded, and give our footage the same treatment.

The reference and our clips show different things, so whole-picture averages say little. Pixels are sorted into kinds first (skin, sky and sea, greenery, warm things,
greys, by brightness) and like is compared with like. Skin moves least.
"""
import cv2
import numpy as np

from . import color

KINDS = {"skin": (48, 26, 10, 48), "warm": (68, 34, 30, 200), "green": (128, 38, 9, 200), "cyan": (208, 38, 6, 200), "blue": (268, 32, 6, 200), "red": (22, 22, 40, 200)}  # hue, half width, chroma from, to
STEPS = np.array([1, 5, 15, 30, 50, 70, 85, 95, 99])


def lch(lab):
    return lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360


def apart(h, at):
    return (h - at + 180) % 360 - 180


def member(L, C, h, kind):
    """0..1: how much a colour belongs to a kind."""
    at, half, lo, hi = KINDS[kind]
    near = np.clip(1.6 * (1 - np.abs(apart(h, at)) / half), 0, 1)
    deep = np.clip((C - lo * .6) / (lo * .8), 0, 1) * np.clip((hi - C) / (.25 * hi), 0, 1)
    light = np.clip((L - 22) / 12, 0, 1) if kind == "skin" else 1
    return near * deep * light


def measure(frames, skip=()):
    """The look of a set of pictures. `skip` are areas (x, y, w, h shares) that hold lettering or bars."""
    px, rough, flat = [], [], []
    for f in frames:
        k = 240 / max(f.shape[:2])
        g = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else f
        keep = np.ones(g.shape[:2], bool)
        for x, y, w, h in skip:
            keep[int(y * g.shape[0]):int(np.ceil((y + h) * g.shape[0])), int(x * g.shape[1]):int(np.ceil((x + w) * g.shape[1]))] = False
        if keep.sum() > 50:
            px.append(color.lab(g)[keep])
        if min(f.shape[:2]) >= 400:  # grain can only be seen at full size, on smooth areas
            y = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hi = y - cv2.GaussianBlur(y, (0, 0), 1.6)
            tex, lum = cv2.blur(np.abs(y - cv2.GaussianBlur(y, (0, 0), 6)), (31, 31)), cv2.blur(y, (31, 31))
            calm = (tex < np.percentile(tex, 12)) & (lum > 40) & (lum < 215)
            if calm.sum() > 2000:
                rough.append(float(hi[calm].std()))
    lab = np.concatenate(px)
    L, C, h = lch(lab)
    out = {"light": [round(float(v), 2) for v in np.percentile(L, STEPS)], "kinds": {}, "n": int(len(L))}
    out["lab_mean"], out["lab_std"] = [round(float(v), 2) for v in lab.mean(0)], [round(float(v), 2) for v in lab.std(0)]
    for zone, (a, b) in {"dark": (0, 22), "middle": (30, 65), "bright": (78, 101)}.items():
        m = (L >= a) & (L < b) & (C < 14)
        out[zone] = {"a": round(float(np.median(lab[m, 1])), 2), "b": round(float(np.median(lab[m, 2])), 2), "share": round(float(m.mean()), 4)} if m.sum() > 200 else None
    for kind in KINDS:
        w = member(L, C, h, kind)
        if w.sum() < .006 * len(L):
            continue
        d = apart(h, KINDS[kind][0])
        out["kinds"][kind] = {"hue": round(float((KINDS[kind][0] + np.average(d, weights=w)) % 360), 1), "chroma": round(float(np.average(C, weights=w)), 2),
                              "light": round(float(np.average(L, weights=w)), 1), "share": round(float(w.sum() / len(L)), 4)}
    edges = [np.average(C[(L >= a) & (L < a + 20)]) if ((L >= a) & (L < a + 20)).sum() > 100 else None for a in (0, 20, 40, 60, 80)]
    out["chroma_by_light"] = [None if v is None else round(float(v), 2) for v in edges]
    out["grain"] = round(float(np.median(rough)) / 255, 4) if rough else 0.0
    return out


def transfer(source, target, strength=.8, skin=.45):
    """Table (.cube order) that gives footage measured as `source` the look measured as `target`.

    Tone goes by brightness, tints by shadows, middle and highlights, and hue and strength of colour kind by kind, only for kinds that both sides show.
    """
    rgb = color.grid()
    lab = color.lab(rgb[None, :, ::-1])[0].astype(np.float64)
    L, C, h = lch(lab)
    a = np.r_[0, np.maximum.accumulate(np.array(source["light"]) + np.arange(len(STEPS)) * 1e-3), 100]
    b = np.r_[min(target["light"][0], 6) * .5, target["light"], max(target["light"][-1], 96)]
    b = np.maximum.accumulate(b)
    want = np.interp(L, a, b) - L
    # Footage of another scene must not be bent into this one: gentle limits, gentlest where the content differs most.
    room = 13.0
    tone = np.interp(L, np.arange(0, 101, 5), np.convolve(np.pad(np.interp(np.arange(0, 101, 5), np.sort(L)[::97], want[np.argsort(L)][::97]), 2, "edge"), np.ones(5) / 5, "valid"))
    L2 = L + strength * room * np.tanh(tone / room)
    order = np.argsort(L)
    L2[order] = np.maximum.accumulate(L2[order] - .15 * L[order]) + .15 * L[order]  # a darker pixel stays darker
    turn, gain = np.zeros_like(h), np.zeros_like(C)
    is_skin = member(L, C, h, "skin")
    for kind, t in target["kinds"].items():
        s = source["kinds"].get(kind)
        if not s:
            continue
        w = member(L, C, h, kind)
        k = skin if kind == "skin" else 1 - .6 * is_skin
        turn += w * k * np.clip(apart(t["hue"], s["hue"]), -22, 22)
        gain += w * k * np.log(np.clip(t["chroma"] / max(s["chroma"], 1), .55, 1.6))
    total = sum(member(L, C, h, k) for k in target["kinds"])
    turn, gain = turn / np.maximum(total, 1), gain / np.maximum(total, 1)
    base = [np.log(np.clip((t + 2) / (s + 2), .6, 1.5)) if s is not None and t is not None else 0 for s, t in zip(source["chroma_by_light"], target["chroma_by_light"])]
    gain += np.interp(L, (10, 30, 50, 70, 90), base) * np.clip(1 - total, 0, 1) * (1 - .6 * is_skin)
    C2, h2 = C * np.exp(strength * gain), np.radians(h + strength * turn)
    a2, b2 = C2 * np.cos(h2), C2 * np.sin(h2)
    zones = {"dark": np.clip((34 - L) / 26, 0, 1), "middle": np.clip(1 - np.abs(L - 48) / 34, 0, 1), "bright": np.clip((L - 62) / 28, 0, 1)}
    for zone, w in zones.items():
        if source.get(zone) and target.get(zone):
            lim = {"dark": 5, "middle": 5, "bright": 11}[zone]
            fade = w * np.clip(1 - (C - 10) / 26, 0, 1) * (1 - .75 * is_skin) * np.clip(L / 8, 0, 1)
            a2 += strength * fade * np.clip(target[zone]["a"] - source[zone]["a"], -lim, lim)
            b2 += strength * fade * np.clip(target[zone]["b"] - source[zone]["b"], -lim, lim)
    out = np.stack([np.clip(L2, 0, 100), a2, b2], -1).astype(np.float32)
    bgr = cv2.cvtColor(out[None], cv2.COLOR_LAB2BGR)[0]
    return np.clip(bgr[:, ::-1], 0, 1)


def alike(a, b):
    """How near two looks are, kind by kind: hue in degrees, strength of colour in percent, black and white points in levels of 100."""
    out = {"black": round(a["light"][0] - b["light"][0], 1), "middle": round(a["light"][4] - b["light"][4], 1), "white": round(a["light"][-1] - b["light"][-1], 1)}
    for k in a["kinds"]:
        if k in b["kinds"]:
            out[k] = {"hue": round(float(apart(a["kinds"][k]["hue"], b["kinds"][k]["hue"])), 1), "chroma": round(100 * (a["kinds"][k]["chroma"] / max(b["kinds"][k]["chroma"], .1) - 1))}
    return out
