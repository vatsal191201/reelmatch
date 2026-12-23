#!/usr/bin/env python3
"""Fetch the picture models, check the installation and prove it with a five-second test render."""
import platform
import sys
import tempfile
import time
from pathlib import Path

from rm_core import cli, media, render, text, vision
from rm_core.plan import refresh_times


def self_test(folder):
    """Render 5 s at full size from a generated clip, then measure the file that came out."""
    clip = folder / "clip.mp4"
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=6", "-c:v", "libx264", "-preset", "ultrafast",
               "-pix_fmt", "yuv420p", clip])
    shot = lambda a, b, at, kind: {"id": 1, "start_frame": a, "end_frame": b, "transition_in": {"type": kind, "frames": 0 if kind == "cut" else 8},
                                   "motion": {"label": "static", "zoom": 1.0}, "clip": {"path": str(clip), "in": at, "zoom": [1.0, 1.1]}}
    plan = {"schema": 1, "kind": "edit", "output": {"width": 1080, "height": 1920, "fps": "30", "audio": "none"},
            "grade": {"strength": .5, "target": {"lab_mean": [55, 5, 10], "lab_std": [20, 10, 12]}},
            "shots": [shot(0, 60, 0, "cut"), shot(60, 150, 2.5, "dissolve")],
            "texts": [{"id": "t1", "text": "It works", "start_frame": 0, "end_frame": 150, "x": .5, "y": .3, "size": .06, "color": "#ffffff", "shadow": True}]}
    out = folder / "test.mp4"
    start = time.time()
    render.render(refresh_times(plan), out, folder / "work", draft=True)
    took = time.time() - start
    info = media.probe(out)
    n = int(media.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries", "stream=nb_read_packets",
                       "-of", "csv=p=0", out]).decode().strip().strip(","))
    if (info["width"], info["height"], info["has_audio"], n) != (1080, 1920, False, 150):
        raise cli.ToolError(f"The test render is wrong: {info['width']}x{info['height']}, {n} frames, audio {info['has_audio']}")
    return {"render": "1080x1920, 150 frames, no audio", "seconds_taken": round(took, 1)}


def picture_test():
    """Every model must load and give an answer of the right kind."""
    import numpy as np
    picture = np.full((270, 480, 3), 120, np.uint8)
    picture[80:200, 180:300] = (30, 60, 200)
    vision.detect(picture)
    mask = vision.Outliner(picture).at([[(240, 140, 1)]])
    if not mask or vision.depth(picture).shape != (270, 480) or vision.describe([picture]).shape[0] != 1 or not len(vision.words("a red box")):
        raise cli.ToolError("The picture models did not answer as expected", "Delete the models folder and run /setup again.")
    vision.release()


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="check the parts, skip the render")
    a = ap.parse_args()
    version = media.run(["ffmpeg", "-version"]).decode().split()[2]
    media.binary("ffprobe")
    encoders = media.run(["ffmpeg", "-hide_banner", "-encoders"]).decode()
    if "libx264" not in encoders:
        raise cli.ToolError("This ffmpeg cannot write H.264", "Install the standard ffmpeg build with /setup.")
    import cv2
    import faster_whisper  # noqa: F401
    import librosa
    import scenedetect
    for name in text.FONTS:
        text.load_font(name, 20)
    text._engine()
    models = vision.fetch_all()
    picture_test()
    result = {"system": f"{platform.system()} {platform.machine()}", "python": sys.version.split()[0], "ffmpeg": version,
              "opencv": cv2.__version__, "librosa": librosa.__version__, "scenedetect": scenedetect.__version__, "models": models}
    if not a.quick:
        with tempfile.TemporaryDirectory(prefix="reelmatch-") as d:
            result["self_test"] = self_test(Path(d))
    return {**result, "next": "Everything is ready. Try /match."}


if __name__ == "__main__":
    cli.main(run)
