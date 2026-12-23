"""What a set of pictures is about, and whether they are day, sunset or night."""
import numpy as np

from . import vision

TOPICS = ["the beach and the sea", "a city and its streets", "mountains and forest", "food and drink", "a concert or a party", "sport", "home and family",
          "a car or road trip", "animals", "a shop or product", "work at a desk", "a garden or park"]
LIGHT = {"day": ["a photo taken on a bright day", "a photo taken on a cloudy day"], "sunset": ["a photo with an orange sunset sky", "a photo of a sunset or sunrise"],
         "night": ["a dark photo at night", "a photo of night lights"]}
ORDER = list(LIGHT)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def share(logits):
    e = np.exp(100 * (logits - logits.max(-1, keepdims=True)))
    return e / e.sum(-1, keepdims=True)


def likeness(vectors, topic):
    """How much each picture looks like a topic given in words."""
    return unit(vectors) @ vision.words("a photo of " + topic)


def light(vectors):
    """Per picture: 0 day, 1 sunset, 2 night, or -1 when it is not clear (a plate of food has no hour)."""
    if not len(vectors):
        return np.zeros(0, int)
    p = share(unit(vectors) @ np.stack([vision.words(w) for two in LIGHT.values() for w in two]).T)
    p = p.reshape(len(p), -1, 2).sum(2)
    return np.where(p.max(1) > .62, p.argmax(1), -1)


def main_topic(vectors, weights=None):
    """The topic most of the pictures share: (topic, its share of them)."""
    best = share(np.stack([likeness(vectors, t) for t in TOPICS], 1)).argmax(1)
    count = np.bincount(best, weights, minlength=len(TOPICS))
    return TOPICS[int(count.argmax())], float(count.max() / max(count.sum(), 1e-9))


def misfit(vectors, topic, fitting=None):
    """0 for pictures as typical of the topic as the rest, up to 1 for pictures that clearly belong to another story."""
    like = likeness(vectors, topic)
    usual = np.median(np.sort(like)[len(like) // 2:]) if fitting is None else fitting
    out = np.clip((usual - .02 - like) / .035, 0, 1)
    food = share(np.stack([likeness(vectors, t) for t in TOPICS], 1)).argmax(1) == TOPICS.index("food and drink")
    return np.where(food, .5 * out, out)  # a meal is part of most stories
