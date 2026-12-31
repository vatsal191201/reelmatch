"""Colour: LAB statistics, look-matching LUTs, HDR to SDR conversion."""
import cv2
import numpy as np

LUT_SIZE = 33


def lab(bgr):
    """uint8 or 0..1 float BGR -> float LAB (L 0..100, a/b about -127..127)."""
    if bgr.dtype == np.uint8:
        bgr = bgr.astype(np.float32) / 255
    return cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2LAB)


def look(frames):
    """Mean and spread of LAB over a list of BGR frames."""
    px = np.concatenate([lab(f).reshape(-1, 3) for f in frames])
    return {"lab_mean": [round(float(v), 2) for v in px.mean(0)], "lab_std": [round(float(v), 2) for v in px.std(0)]}


def grid(size=LUT_SIZE):
    """All LUT inputs as RGB in .cube order (red changes fastest)."""
    s = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(s, s, s, indexing="ij")
    return np.stack([r, g, b], -1).reshape(-1, 3)


def write_cube(path, rgb):
    size = round(len(rgb) ** (1 / 3))
    lines = [f"LUT_3D_SIZE {size}"] + ["%.6f %.6f %.6f" % tuple(p) for p in np.clip(rgb, 0, 1)]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def chroma(look):
    """How far a look's colours stand from grey: root mean square, from its mean and spread."""
    (_, ma, mb), (_, sa, sb) = look["lab_mean"], look["lab_std"]
    return float(np.sqrt(ma * ma + mb * mb + sa * sa + sb * sb))


def match_lut(source, target, strength=0.7):
    """LUT giving `source` the contrast and the boldness of `target`.

    Colours move away from grey or toward it, each in its own hue. They are not pulled to the reel's average tint:
    that turned a blue sea grey because the reel's other shots were warm. Only a slight tint is taken over.
    Colours that are bold already move less, and skin moves least. Pure black and white stay neutral.
    """
    rgb = grid()
    L = lab(rgb[None, :, ::-1])[0]
    sm, ss = np.array(source["lab_mean"]), np.array(source["lab_std"])
    tm, ts = np.array(target["lab_mean"]), np.array(target["lab_std"])
    light = (L[:, 0] - sm[0]) * np.clip(ts[0] / max(ss[0], 1.0), .8, 1.3) + sm[0] + np.clip(tm[0] - sm[0], -14, 14)
    more = np.clip(chroma(target) / max(chroma(source), 4.0), .65, 1.9) - 1
    C, hue = np.hypot(L[:, 1], L[:, 2]), np.degrees(np.arctan2(L[:, 2], L[:, 1]))
    if more > 0:
        skin = np.clip(1 - np.abs(hue - 52) / 32, 0, 1) * np.clip((L[:, 0] - 20) / 15, 0, 1) * np.clip((48 - C) / 12, 0, 1)
        more = more * np.clip(1 - C / 110, 0, 1) * (1 - .7 * np.minimum(skin * 2, 1))
    out = np.stack([light, *(L[:, 1:] * (1 + more)[:, None] if np.ndim(more) else L[:, 1:] * (1 + more)).T], 1)
    out[:, 1:] += np.clip((tm - sm)[1:] * .15, -2, 2)
    protect = np.clip(np.minimum(L[:, 0], 100 - L[:, 0]) / 18, 0, 1)[:, None]
    out = L + (out - L) * protect * strength
    out[:, 0] = np.clip(out[:, 0], 0, 100)
    bgr = cv2.cvtColor(out[None].astype(np.float32), cv2.COLOR_LAB2BGR)[0]
    return np.clip(bgr[:, ::-1], 0, 1)


def distance(a, b):
    """How far apart two looks are (LAB units, mean plus half the spread difference)."""
    dm = np.linalg.norm(np.subtract(a["lab_mean"], b["lab_mean"]))
    ds = np.linalg.norm(np.subtract(a["lab_std"], b["lab_std"]))
    return float(dm + 0.5 * ds)


def hdr_lut(kind, size=LUT_SIZE):
    """BT.2020 PQ or HLG signal -> BT.709 SDR. HDR reference white (203 nits) lands near 88% signal."""
    e = grid(size).astype(np.float64)
    if kind == "pq":
        m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
        p = e ** (1 / m2)
        nits = 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)
    else:
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        scene = np.where(e <= 0.5, e ** 2 / 3, (np.exp((e - c) / a) + b) / 12)
        y = scene @ [0.2627, 0.6780, 0.0593]
        nits = 1000 * scene * np.maximum(y, 1e-9)[:, None] ** 0.2
    rgb = nits / 203 @ np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]).T
    # A little under full exposure with an early shoulder: phone HDR puts skin and pale walls close to white.
    rgb = np.maximum(.8 * rgb, 0)
    peak = np.maximum(rgb.max(1, keepdims=True), 1e-9)
    knee, top = 0.55, .8 * 1000 / 203
    over = np.maximum(peak - knee, 0)
    span = 1 - knee
    # Smooth shoulder: slope 1 at the knee, reaching 1.0 at 1000 nits.
    bend = knee + span * (1 - np.exp(-over / span)) / (1 - np.exp(-(top - knee) / span))
    mapped = np.where(peak <= knee, peak, np.minimum(bend, 1))
    return np.clip(rgb * mapped / peak, 0, 1) ** (1 / 2.4)
