"""Tempo and beat grid of the reference's soundtrack."""
import numpy as np

from . import media


def beats(path, duration):
    """Beat times plus how far to trust them (0..1). Times are in seconds."""
    import librosa
    rate, hop = 22050, 256
    y = media.read_audio(path, rate=rate, channels=1)[:, 0]
    empty = {"tempo_bpm": None, "beats": [], "confidence": 0.0}
    if len(y) < rate or np.abs(y).max() < 1e-3:
        return empty
    env = librosa.onset.onset_strength(y=y, sr=rate, hop_length=hop)
    if env.max() <= 0:
        return empty
    tempo = float(librosa.feature.tempo(onset_envelope=env, sr=rate, hop_length=hop)[0])
    idx = track(env, 60 * rate / hop / tempo)
    if len(idx) < 4:
        return empty
    t = refine(y, rate, idx * hop / rate)
    # The tracker's own tempo is quantised to whole hops (2-3 BPM at 120). The slope of
    # beat time against beat number is not.
    k = np.arange(len(t))
    slope, offset = np.polyfit(k, t, 1)
    keep = np.abs(t - (slope * k + offset)) < 0.12 * slope
    if keep.sum() >= 4:
        slope, offset = np.polyfit(k[keep], t[keep], 1)
    steady = float(np.mean(np.abs(t - (slope * k + offset)) < 0.08 * slope))
    # Trackers like to lock onto every second beat. If the halfway points hit as hard, count them.
    hit = lambda when: np.median([env[max(0, i - 3):i + 4].max() for i in (np.asarray(when) * rate / hop).astype(int) if i < len(env)])
    if steady > 0.8 and 120 / slope <= 170 and hit(t[:-1] + slope / 2) > 0.45 * hit(t):
        slope /= 2
    if steady > 0.8:
        # A steady track gets a clean grid over its whole length.
        first = int(np.ceil(-offset / slope - 0.05))
        grid = offset + slope * np.arange(first, int((duration - offset) / slope) + 1)
        t = grid[(grid > -0.02) & (grid <= duration)]
    on = np.array([env[max(0, i - 2):i + 3].max() for i in idx])
    contrast = float(np.clip((on.mean() / (env.mean() + 1e-9) - 1) / 3, 0, 1))
    return {"tempo_bpm": round(60 / slope, 2), "beats": [round(max(0.0, float(v)), 4) for v in t],
            "confidence": round(contrast * steady, 3)}


def settle_phase(beat, cuts, duration):
    """Use the cuts to decide where in the bar the beat falls.

    A loud off-beat hat can pull the tracker half a beat late with full confidence. Editors cut on the beat, so when most cuts
    share one phase of the measured tempo and the tracker's grid misses them, the cuts are right.
    """
    if not beat["beats"] or len(cuts) < 4:
        return beat
    p, cuts = 60 / beat["tempo_bpm"], np.asarray(cuts, float)
    near = lambda phase: np.abs((cuts - phase + p / 2) % p - p / 2)
    hits = lambda phase: float(np.mean(near(phase) < .035))
    now = beat["beats"][len(beat["beats"]) // 2] % p
    best = max(np.linspace(0, p, 240, endpoint=False), key=lambda f: (hits(f), -near(f).mean()))
    if hits(best) < .6 or hits(now) > hits(best) - .3:
        return beat
    on = cuts[near(best) < .035]
    best += float(np.median((on - best + p / 2) % p - p / 2))
    grid = np.arange(best % p, duration, p)
    return {**beat, "beats": [round(float(t), 4) for t in grid], "phase_from_cuts": True, "moved_by": round(float((best - now + p / 2) % p - p / 2), 3)}


def track(env, period, tightness=100):
    """Dynamic-programming beat tracker (Ellis 2007), the method librosa.beat uses.

    Written out in numpy because librosa's version compiles itself on every run, which
    takes longer than all the rest of the analysis of a short reel.
    """
    p = max(2, round(period))
    local = np.convolve(env / (env.std(ddof=1) + 1e-9), np.exp(-.5 * (np.arange(-p, p + 1) * 32 / p) ** 2), "same")
    back = np.arange(-2 * p, -(p // 2) + 1)
    cost = -tightness * np.log(-back / p) ** 2
    total, link = np.zeros(len(local)), np.full(len(local), -1)
    for i in range(len(local)):
        prev = i + back
        ok = prev >= 0
        if ok.any():
            s = cost[ok] + total[prev[ok]]
            k = int(np.argmax(s))
            if s[k] > 0 or link[prev[ok][k]] >= 0:
                total[i], link[i] = local[i] + s[k], prev[ok][k]
                continue
        total[i] = local[i]
    peaks = np.flatnonzero((total[1:-1] > total[:-2]) & (total[1:-1] >= total[2:])) + 1
    if not len(peaks):
        return np.array([], int)
    at = int(peaks[total[peaks] >= .5 * np.median(total[peaks])][-1])
    out = []
    while at >= 0:
        out.append(at)
        at = int(link[at])
    return np.array(out[::-1], int)


def refine(y, rate, times):
    """Move each beat onto the steepest energy rise nearby; trackers land a hop or two off."""
    win = int(0.004 * rate)
    power = np.convolve(y ** 2, np.ones(win) / win, "same")[::win // 2]
    rise = np.maximum(np.diff(np.log(power + 1e-6)), 0) * np.sqrt(power[1:])
    per = win // 2 / rate
    out = []
    for t in times:
        c, r = int(t / per), int(0.045 / per)
        seg = rise[max(0, c - r):c + r]
        out.append((max(0, c - r) + int(np.argmax(seg))) * per if len(seg) and seg.max() > 0.2 * rise.max() else t)
    return np.array(out)


def snap(frame, beat_times, fps, tolerance):
    """Nearest beat's frame if within `tolerance` frames, else the frame unchanged."""
    if not beat_times or tolerance <= 0:
        return frame
    b = round(min(beat_times, key=lambda t: abs(t * fps - frame)) * fps)
    return b if abs(b - frame) <= tolerance else frame
