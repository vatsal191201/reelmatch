"""ffmpeg/ffprobe plumbing: probing, decoding exact frame counts, encoding."""
import functools
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

import numpy as np

from .cli import ToolError

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts", ".m2ts", ".webm", ".3gp", ".mpg", ".mpeg", ".mxf"}
STANDARD_FPS = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
                Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60)]


@functools.cache
def binary(name):
    override = os.environ.get(f"REELMATCH_{name.upper()}")
    found = override or shutil.which(name)
    if not found:
        spots = ["/opt/homebrew/bin/" + name, "/usr/local/bin/" + name]
        if sys.platform == "win32":  # winget changes PATH only for new terminals
            packages = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet")
            spots += [os.path.join(packages, "Links", name + ".exe")]
            spots += glob.glob(os.path.join(packages, "Packages", "*FFmpeg*", "**", name + ".exe"), recursive=True)
        found = next((s for s in spots if os.path.exists(s)), None)
    if not found:
        raise ToolError(f"{name} is not installed", "Run /setup first.")
    return found


def run(args, **kw):
    """Run ffmpeg/ffprobe; raise with the tail of its log on failure."""
    p = subprocess.run([binary(args[0]), *map(str, args[1:])], capture_output=True, stdin=subprocess.DEVNULL, **kw)
    if p.returncode:
        tail = p.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
        raise ToolError(f"{args[0]} failed: " + " | ".join(tail))
    return p.stdout


def nearest_fps(rate):
    """Snap a measured rate to a standard one (within 1.5%), else to a whole number."""
    rate = Fraction(rate)
    best = min(STANDARD_FPS, key=lambda f: abs(f - rate))
    if abs(best - rate) / best < Fraction(15, 1000):
        # 29.97 and 30 are 0.1% apart: prefer whichever is really closest.
        return best
    return Fraction(max(1, min(60, round(rate))))


def probe(path):
    path = Path(path)
    if not path.is_file():
        raise ToolError(f"No such file: {path}")
    data = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    video = [s for s in data["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not video:
        raise ToolError(f"{path.name} has no video in it")
    v = video[0]
    rotation = 0
    for side in v.get("side_data_list", []):
        if "rotation" in side:
            rotation = int(round(float(side["rotation"]))) % 360
    w, h = int(v["width"]), int(v["height"])
    sar = v.get("sample_aspect_ratio", "1:1").replace(":", "/")
    sar = Fraction(sar) if sar not in ("0/1", "N/A") else Fraction(1)
    w = round(w * sar)
    if rotation in (90, 270):
        w, h = h, w
    avg = Fraction(v["avg_frame_rate"]) if v.get("avg_frame_rate", "0/0") != "0/0" else Fraction(0)
    raw = Fraction(v["r_frame_rate"]) if v.get("r_frame_rate", "0/0") != "0/0" else avg
    avg = avg or raw or Fraction(30)
    trc = v.get("color_transfer", "")
    duration = float(v.get("duration") or data["format"].get("duration") or 0)
    return {
        "path": str(path.resolve()), "name": path.name, "width": w, "height": h, "rotation": rotation,
        "fps": str(nearest_fps(avg)), "fps_measured": round(float(avg), 3),
        "vfr": bool(raw and abs(raw - avg) / avg > Fraction(1, 200)),
        "duration": round(duration, 4), "codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "matrix": v.get("color_space", "unknown"),
        "hdr": {"smpte2084": "pq", "arib-std-b67": "hlg"}.get(trc),
        "square_pixels": sar == 1,
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


def even(x):
    return max(2, int(round(x / 2)) * 2)


def colour_chain(info, width, height, workdir, lut=None, native=None):
    """Filters that scale to width x height and end in display-ready BT.709.

    `native` is the picture's size on entry. When enlarging, colour work happens before the
    scale-up, on fewer pixels. LUTs are referenced by bare filename and ffmpeg runs inside
    `workdir`, which sidesteps escaping of Windows drive letters and odd folder names.
    """
    from . import color
    nw, nh = native or (info["width"], info["height"])
    small = (lut or info["hdr"]) and nw * nh < width * height
    first = f"scale={even(nw)}:{even(nh)}" if small else f"scale={width}:{height}"
    chain = []
    if info["hdr"]:
        name = f"hdr_{info['hdr']}.cube"
        if not (Path(workdir) / name).exists():
            color.write_cube(Path(workdir) / name, color.hdr_lut(info["hdr"]))
        chain += [f"{first}:in_color_matrix=bt2020:flags=bicubic", "format=gbrp10le", f"lut3d=file={name}:interp=tetrahedral"]
    else:
        # Untagged files: players assume BT.709 for HD, ffmpeg would assume BT.601.
        guess = info["matrix"] in ("unknown", "", None) and max(info["width"], info["height"]) >= 1280
        chain += [f"{first}:flags=bicubic" + (":in_color_matrix=bt709" if guess else "")]
    if lut:
        chain += ["format=gbrp", f"lut3d=file={lut}:interp=tetrahedral"]
    if small:
        chain += [f"scale={width}:{height}:flags=bicubic"]
    return chain


def read_frames(info, width, height, fps, start=0.0, count=None, speed=1.0, crop=None, lut=None, workdir=None, rough=False):
    """Yield BGR frames at a constant fps, exactly `count` of them if given.

    `crop` = (left, top, width, height) as fractions of the picture; it is taken first and
    then scaled to width x height, so nothing off screen is ever processed.
    `rough` skips frames no other frame depends on, which is quicker and fine for measuring a few frames a second.
    """
    workdir = str(workdir or lut_dir())
    vf = []
    if speed != 1.0:
        vf.append(f"setpts=(PTS-STARTPTS)/{speed:.6f}")
    vf += [f"fps=fps={fps}:start_time=0" if speed == 1.0 else f"fps=fps={fps}"]
    if count:
        vf.append("tpad=stop_mode=clone:stop_duration=30")
    native = None
    if crop:
        x, y, w, h = crop
        vf.append(f"crop=iw*{w:.6f}:ih*{h:.6f}:iw*{x:.6f}:ih*{y:.6f}")
        native = info["width"] * w, info["height"] * h
    vf += colour_chain(info, width, height, workdir, lut, native)
    vf += ["setsar=1", "format=bgr24"]
    cmd = [binary("ffmpeg"), "-v", "error", "-nostdin"]
    if big := info["width"] * info["height"] > 2.5e6:  # every decoding thread holds several full pictures
        cmd += ["-threads", "3"]
    if rough and (big or info["fps_measured"] > 40):
        cmd += ["-skip_frame", "noref"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", info["path"], "-map", "0:v:0", "-an", "-sn", "-vf", ",".join(vf)]
    if count:
        cmd += ["-frames:v", str(count)]
    cmd += ["-f", "rawvideo", "-"]
    size = width * height * 3
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL, cwd=workdir, bufsize=size)
        got = 0
        try:
            while count is None or got < count:
                buf = p.stdout.read(size)
                if len(buf) < size:
                    break
                got += 1
                yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
        finally:
            finished = count is None or got < count
            p.stdout.close()
            if not finished:
                p.kill()
            p.wait()
        if (finished and p.returncode) or (count and got < count):
            err.seek(0)
            tail = err.read().decode("utf-8", "replace").strip().splitlines()[-4:]
            raise ToolError(f"Could not read {info['name']} at {start:.2f}s ({got} of {count or 'all'} frames): " + " | ".join(tail))


def ahead(frames, depth=6):
    """Decode in the background so ffmpeg works while the previous frame is being drawn."""
    box, stop = queue.Queue(depth), threading.Event()

    def hand_over(item):
        while not stop.is_set():
            try:
                return box.put(item, timeout=.1)
            except queue.Full:
                pass

    def work():
        try:
            for f in frames:
                hand_over((f, None))
                if stop.is_set():
                    break
            hand_over((None, None))
        except Exception as e:  # noqa: BLE001 - re-raised in the consumer
            hand_over((None, e))
        finally:
            frames.close()
    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        while True:
            f, err = box.get()
            if err:
                raise err
            if f is None:
                return
            yield f
    finally:
        stop.set()
        t.join()


@functools.cache
def lut_dir():
    d = tempfile.mkdtemp(prefix="reelmatch-")
    import atexit
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return d


class Writer:
    """Pipe BGR frames to an H.264 file tagged BT.709. No audio unless a wav is supplied."""

    def __init__(self, path, width, height, fps, wav=None, draft=False, crf=None):
        self.path, self.count = Path(path), 0
        self.err = tempfile.TemporaryFile()
        cmd = [binary("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-"]
        if wav:
            cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]
        # Tag the frames as well as the stream: newer ffmpeg only believes the frames.
        cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                       "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709",
                "-c:v", "libx264", "-preset", "veryfast" if draft else "medium", "-crf", str(crf or (23 if draft else 18)),
                "-threads", "4", "-rc-lookahead", "24",  # the encoder's queue of full pictures is the largest single use of memory
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-movflags", "+faststart", str(self.path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.err)

    def write(self, frame):
        try:
            self.p.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError):
            self.close()
            raise ToolError("The video encoder stopped early")
        self.count += 1

    def close(self):
        if self.p.stdin and not self.p.stdin.closed:
            try:
                self.p.stdin.close()
            except OSError:
                pass
        if self.p.wait():
            self.err.seek(0)
            raise ToolError("Encoding failed: " + self.err.read().decode("utf-8", "replace")[-400:])

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if kind:
            self.p.kill()
            self.p.wait()
        else:
            self.close()


def make_proxy(info, dst, width=540):
    """Constant-frame-rate silent working copy; frame n is at exactly n/fps."""
    w, h = even(width), even(width * info["height"] / info["width"])
    n = 0
    with Writer(dst, w, h, info["fps"], draft=True, crf=17) as out:
        for frame in read_frames(info, w, h, info["fps"]):
            out.write(frame)
            n += 1
    if not n:
        raise ToolError(f"{info['name']} has no readable frames")
    return n


def read_audio(path, start=None, duration=None, rate=48000, channels=2, speed=1.0):
    """Decode audio to float32 [samples, channels]."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.6f}"]
    if duration:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-i", path, "-map", "0:a:0", "-vn"]
    if speed != 1.0:
        cmd += ["-af", f"atempo={min(2.0, max(0.5, speed)):.6f}"]
    raw = run(cmd + ["-ac", channels, "-ar", rate, "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32).reshape(-1, channels)
