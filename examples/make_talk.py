#!/usr/bin/env python3
"""A synthetic talking clip: computer speech with retakes, hesitations and dead air (needs ffmpeg with flite)."""
import sys
from pathlib import Path

from synth import Scene
from rm_core import media

SCRIPT = [("Three things changed how I plan my week.", 1.2),
          ("First, I write down only", 1.0),
          ("Sorry, let me start again.", .9),
          ("First, I write down only five tasks.", 1.4),
          ("Second, I book the hard work before lunch.", 1.6),
          ("The weather was fairly nice on that day.", 1.2),
          ("Third, I stop at six every evening.", 1.3),
          ("Try it for one week and tell me what happens.", .8)]


def make(path, size=(270, 480), fps="30"):
    path = Path(path)
    parts, chain = [], []
    for i, (words, gap) in enumerate(SCRIPT):
        safe = words.replace(",", "\\,").replace(":", "")
        parts.append(f"flite=text='{safe}':voice=slt,aresample=16000,apad=pad_dur={gap}[a{i}]")
        chain.append(f"[a{i}]")
    wav = path.with_suffix(".wav")
    media.run(["ffmpeg", "-v", "error", "-y", "-filter_complex", ";".join(parts) + ";" + "".join(chain) + f"concat=n={len(SCRIPT)}:v=0:a=1[a]",
               "-map", "[a]", "-ar", "48000", wav])
    secs = float(media.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav]))
    scene = Scene("hills", "dawn", 40)
    n = int(secs * int(fps))
    with media.Writer(path, *size, fps, wav=wav, draft=True) as out:
        for k in range(n):
            out.write(scene.frame(k / n, *size, t=k / int(fps)))
    wav.unlink()
    return secs


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "work" / "talking.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{out} ({make(out):.1f}s)")
