"""What is in a picture: objects, outlines, distance and subject. Four small models, all on the CPU.

Weights are fetched by /setup into models/ (never committed) and checked against the hashes below.
"""
import ctypes
import functools
import gc
import hashlib
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .cli import ToolError, log
from .plan import ROOT

_HF = "https://huggingface.co/{}/resolve/{}/{}"
_SAM = ("Acly/MobileSAM", "0d3b403339b4674a82493d5e97964dd78089ddc8")
_CLIP = ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523")
# file: (what it is, licence, bytes, sha256, address)
MODELS = {
    "outline_encoder.onnx": ("MobileSAM, outlines", "MIT", 28157093, "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749",
                             _HF.format(*_SAM, "mobile_sam_image_encoder.onnx")),
    "outline_decoder.onnx": ("MobileSAM, outlines", "MIT", 16496559, "8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe",
                             _HF.format(*_SAM, "sam_mask_decoder_multi.onnx")),
    "depth.onnx": ("Depth Anything V2 Small, near and far", "Apache-2.0", 27258801, "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
                   _HF.format("onnx-community/depth-anything-v2-small", "4472b7362082ad9968fee890ca0f1e5aca36b93d", "onnx/model_quantized.onnx")),
    "detect.onnx": ("YOLOX-S, people and things", "Apache-2.0", 35858002, "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
                    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"),
    "clip_image.onnx": ("CLIP ViT-B/32, subject", "MIT", 89117001, "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
                        _HF.format(*_CLIP, "onnx/vision_model_quantized.onnx")),
    "clip_text.onnx": ("CLIP ViT-B/32, subject", "MIT", 64504507, "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
                       _HF.format(*_CLIP, "onnx/text_model_quantized.onnx")),
    "clip_tokenizer.json": ("CLIP ViT-B/32, subject", "MIT", 2224119, "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
                            _HF.format(*_CLIP, "tokenizer.json")),
}
COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow "
        "elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
        "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair "
        "couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase "
        "scissors teddy_bear hair_drier toothbrush").split()


def folder():
    return Path(os.environ.get("REELMATCH_MODELS", ROOT / "models"))


def fetch_all():
    """Download whatever is missing. Returns what each file is, for the setup report."""
    folder().mkdir(parents=True, exist_ok=True)
    for name, (what, _, size, sha, url) in MODELS.items():
        path = folder() / name
        if path.exists() and path.stat().st_size == size and _sha(path) == sha:
            continue
        log(f"Fetching {what} ({size / 1e6:.0f} MB)...")
        part = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, part)
        except OSError as e:
            raise ToolError(f"Could not download {name}: {e}", "Check the internet connection and run setup again.")
        if _sha(part) != sha:
            part.unlink()
            raise ToolError(f"{name} did not arrive intact", "Run setup again.")
        part.replace(path)
    return {n: {"model": m[0], "licence": m[1], "megabytes": round(m[2] / 1e6, 1)} for n, m in MODELS.items()}


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@functools.cache
def _net(name):
    import onnxruntime
    path = folder() / name
    if not path.exists():
        raise ToolError(f"The picture model {name} is missing", "Run /setup first.")
    # Without the arena, memory goes back to the computer after every picture instead of being kept for the next.
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False
    if name == "outline_decoder.onnx":  # small, and asked dozens of questions at a time: quickest as four single-threaded runs side by side
        options.enable_cpu_mem_arena, options.intra_op_num_threads = True, 1
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def release():
    """Let go of every loaded model; the next use loads it again."""
    _net.cache_clear()
    gc.collect()
    if sys.platform == "linux":  # glibc keeps freed memory to itself until asked
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError):
            pass


def _tensor(bgr, size, mean=(.485, .456, .406), std=(.229, .224, .225)):
    shrink = size[0] * size[1] < bgr.shape[0] * bgr.shape[1]
    rgb = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)[..., ::-1].astype(np.float32) / 255
    return ((rgb - np.float32(mean)) / np.float32(std)).transpose(2, 0, 1)[None]


# ---------- things and people ----------

def detect(bgr, floor=.35):
    """[{kind, score, box:(x0,y0,x1,y1)}] in pixels, strongest first."""
    h, w = bgr.shape[:2]
    k = 640 / max(h, w)
    pad = np.full((640, 640, 3), 114, np.uint8)
    small = cv2.resize(bgr, (round(w * k), round(h * k)))
    pad[:small.shape[0], :small.shape[1]] = small
    out = _net("detect.onnx").run(None, {"images": pad.astype(np.float32).transpose(2, 0, 1)[None]})[0][0]
    grids = [(np.stack(np.meshgrid(np.arange(640 // s), np.arange(640 // s)), -1).reshape(-1, 2), s) for s in (8, 16, 32)]
    at, stride = np.concatenate([g for g, _ in grids]), np.concatenate([np.full(len(g), s) for g, s in grids])[:, None]
    centre, size = (out[:, :2] + at) * stride / k, np.exp(out[:, 2:4]) * stride / k
    scores = out[:, 4:5] * out[:, 5:]
    kind, best = scores.argmax(1), scores.max(1)
    boxes = np.concatenate([centre - size / 2, size], 1)
    keep = np.flatnonzero(best > floor)
    # Boxes are pushed apart by class so that a dog does not suppress its owner.
    picked = cv2.dnn.NMSBoxes((boxes[keep] + np.c_[kind[keep] * 1e4, kind[keep] * 1e4, kind[keep] * 0, kind[keep] * 0]).tolist(), best[keep].tolist(), floor, .5)
    found = []
    for i in keep[np.array(picked, int).ravel()] if len(picked) else []:
        x, y, bw, bh = boxes[i]
        found.append({"kind": COCO[kind[i]].replace("_", " "), "score": float(best[i]),
                      "box": (float(max(0, x)), float(max(0, y)), float(min(w, x + bw)), float(min(h, y + bh)))})
    return sorted(found, key=lambda d: -d["score"])


# ---------- outlines ----------

class Outliner:
    """Outlines of whatever is under given points of one picture."""

    def __init__(self, bgr):
        self.h, self.w = bgr.shape[:2]
        self.k = 1024 / max(self.h, self.w)
        self.size = round(self.w * self.k), round(self.h * self.k)
        small = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA if self.k < 1 else cv2.INTER_CUBIC)
        self.code = _net("outline_encoder.onnx").run(None, {"input_image": small[..., ::-1].astype(np.float32)})[0]

    def at(self, groups):
        """For each group of (x, y, wanted) points: three candidate masks as (score, steadiness, soft mask at 256)."""
        net = _net("outline_decoder.onnx")

        def ask(g):
            pts = np.float32([[(x * self.k, y * self.k) for x, y, _ in g] + [(0, 0)]])
            lab = np.float32([[int(want) for _, _, want in g] + [-1]])
            iou, low = net.run(["iou_predictions", "low_res_masks"], {
                "image_embeddings": self.code, "point_coords": pts, "point_labels": lab, "mask_input": np.zeros((1, 1, 256, 256), np.float32),
                "has_mask_input": np.zeros(1, np.float32), "orig_im_size": np.float32([64, 64])})
            low = low[0, 1:]
            firm = (low > 1).sum((1, 2)) / np.maximum((low > -1).sum((1, 2)), 1)  # an outline that hardly depends on the threshold
            return [(float(iou[0, c + 1]), float(firm[c]), low[c]) for c in range(3)]
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(ask, groups))

    def full(self, low):
        """A 256-pixel soft mask as crisp 0..1 coverage at the picture's own size."""
        big = cv2.resize(low, (1024, 1024), interpolation=cv2.INTER_CUBIC)[:self.size[1], :self.size[0]]
        big = cv2.resize(big, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        return tidy(np.clip(big * .7 + .5, 0, 1).astype(np.float32))

    def inside(self, box, others=()):
        """The thing filling a detector's box: its mask, and how well the mask agrees with the box."""
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        spots = [(x0 + w * u, y0 + h * v) for u, v in ((.5, .5), (.5, .25), (.5, .7), (.4, .4), (.6, .4))]
        away = [(x, y, 0) for x, y in others][:4]
        groups = [[(*spots[0], 1), (*spots[1], 1), (*spots[2], 1), *away], [(*spots[0], 1), (*spots[1], 1), *away],
                  [(*spots[3], 1), (*spots[4], 1), (*spots[2], 1), *away], [(*spots[0], 1), *away]]
        best = (0.0, None)
        k = self.k / 4
        want = np.zeros((256, 256), bool)
        want[int(y0 * k):int(np.ceil(y1 * k)), int(x0 * k):int(np.ceil(x1 * k))] = True
        for trio in self.at(groups):
            for score, firm, low in trio:
                m = low > 0
                if not m.any():
                    continue
                ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
                b = np.zeros_like(want)
                b[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = True
                fit = (b & want).sum() / (b | want).sum() * (m & want).sum() / m.sum() * (.5 + .5 * score) * (.5 + .5 * firm)
                if fit > best[0]:
                    best = (float(fit), low)
        return (self.full(best[1]) if best[1] is not None else None), best[0]


def tidy(mask, least=.04):
    """Keep the pieces that matter and close pinholes."""
    hard = (mask > .5).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(hard)
    if n > 2:
        big = stats[1:, 4].max()
        drop = np.isin(lbl, [i for i in range(1, n) if stats[i, 4] < least * big])
        mask = np.where(drop, 0, mask)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats((mask <= .5).astype(np.uint8))
    holes = np.isin(lbl, [i for i in range(1, n) if stats[i, 4] < .0004 * mask.size])
    return np.where(holes, 1, mask).astype(np.float32)


def people(bgr, floor=.35, outliner=None):
    """Everyone in the picture, most prominent first: [{mask, box, area, fit, score}]."""
    h, w = bgr.shape[:2]
    boxes = [d for d in detect(bgr, floor) if d["kind"] == "person"]
    if not boxes:
        return []
    o, out = outliner or Outliner(bgr), []
    for d in boxes[:6]:
        x0, y0, x1, y1 = d["box"]
        others = [((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2) for b in boxes if b is not d]
        others = [p for p in others if not (x0 < p[0] < x1 and y0 < p[1] < y1)]
        mask, fit = o.inside(d["box"], others)
        if mask is not None and fit > .35:
            out.append({"mask": mask, "box": d["box"], "area": float((mask > .5).mean()), "fit": fit, "score": d["score"]})
    return sorted(out, key=lambda p: -p["area"])


# ---------- near and far ----------

def depth(bgr, long=518):
    """Nearness of every pixel, 0 (far) to 1 (near), at the picture's size."""
    h, w = bgr.shape[:2]
    k = long / max(h, w)
    size = max(14, round(w * k / 14) * 14), max(14, round(h * k / 14) * 14)
    d = _net("depth.onnx").run(None, {"pixel_values": _tensor(bgr, size)})[0][0]
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip((d - d.min()) / max(float(np.ptp(d)), 1e-6), 0, 1)


# ---------- subject ----------

def describe(bgrs):
    """One unit vector per picture; pictures of the same kind of thing point the same way."""
    if not len(bgrs):
        return np.zeros((0, 512), np.float32)
    x = np.concatenate([_tensor(b, (224, 224), (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)) for b in bgrs])
    v = np.concatenate([_net("clip_image.onnx").run(None, {"pixel_values": x[i:i + 8]})[0] for i in range(0, len(x), 8)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@functools.lru_cache(maxsize=512)
def words(text):
    """The same kind of vector for a description in words."""
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(folder() / "clip_tokenizer.json"))
    ids = t.encode(text).ids[:77]
    v = _net("clip_text.onnx").run(None, {"input_ids": np.array([ids], np.int64)})[0][0]
    return v / np.linalg.norm(v)


def name(vectors, labels, prompt="a photo of a {}"):
    """Best label for each picture vector, with a 0..1 share of belief."""
    if not len(vectors):
        return []
    logits = 100 * np.asarray(vectors) @ np.stack([words(prompt.format(l)) for l in labels]).T
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return [(labels[i], float(row[i])) for i, row in zip(p.argmax(1), p)]
