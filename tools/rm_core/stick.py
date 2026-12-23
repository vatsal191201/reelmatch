"""Keep a shape on the thing it was drawn on while the thing, or the camera, moves."""
import cv2
import numpy as np

SHORT = 540  # tracking happens at this size; positions are far finer than a pixel


def soften(mask, picture, radius=4, eps=60.0, middle=.5):
    """Pull a mask's edge onto the picture's own edge (guided filter), so hair and leaves are not cut with scissors.

    A `middle` below a half lets the shape reach a little further out, for fills that must cover the whole thing.
    """
    I, p = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32), mask.astype(np.float32)
    size = (2 * radius + 1,) * 2
    mean = lambda x: cv2.blur(x, size)
    mi, mp = mean(I), mean(p)
    a = (mean(I * p) - mi * mp) / (mean(I * I) - mi * mi + eps)
    out = mean(a) * I + mean(mp - a * mi)
    return np.clip((out - middle) * 1.6 + .5, 0, 1)


class Follower:
    """Follows a region from the frame it was drawn on. Every frame is measured against that first one, so errors do not add up."""

    def __init__(self, frame, mask):
        h, w = frame.shape[:2]
        self.k = min(1.0, SHORT / min(h, w))
        self.first = self._grey(frame)
        small = cv2.resize(mask.astype(np.float32), self.first.shape[::-1], interpolation=cv2.INTER_AREA)
        hard = (small > .5).astype(np.uint8)
        self.last, self.sure = np.float32([[1, 0, 0], [0, 1, 0]]), True
        grown = cv2.dilate(hard, np.ones((9, 9), np.uint8))
        # The thing's own texture first. A flat thing (a silhouette, a white wall) is followed by its outline.
        self.points = self._features(hard)
        if len(self.points) < 14:
            self.points = np.concatenate([self.points, self._features(grown)])
        if len(self.points) < 6:
            self.points = np.concatenate([self.points, self._features(cv2.dilate(hard, np.ones((61, 61), np.uint8)))])
        ys, xs = np.nonzero(hard)
        self.centre = (xs.mean(), ys.mean()) if len(xs) else (self.first.shape[1] / 2, self.first.shape[0] / 2)

    def _grey(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA) if self.k < 1 else g

    def _features(self, mask):
        p = cv2.goodFeaturesToTrack(self.first, 220, .004, 4, mask=mask)
        return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2)

    def at(self, frame):
        """Transform (2x3, in the frame's own pixels) from the first frame to this one."""
        now = self._grey(frame)
        if len(self.points) >= 4:
            # Turn and scale the first frame the way the thing had turned by the last one, and look only for what changed since.
            # Two passes: the second starts so close that the patches line up even on a fast turn.
            for _ in range(2):
                p = self.points @ self.last[:, :2].T + self.last[:, 2]
                guess = cv2.warpAffine(self.first, self.last, self.first.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                opt = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 40, .003))
                p32 = p[:, None].astype(np.float32)
                q, ok, _ = cv2.calcOpticalFlowPyrLK(guess, now, p32, None, **opt)
                r, ok2, _ = cv2.calcOpticalFlowPyrLK(now, guess, q, None, **opt)
                good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(r[:, 0] - p, axis=1) < .7)
                found = self._fit(self.points[good], q[:, 0][good], p[good])
                self.sure = found is not None
                if found is None:
                    break
                self.last = np.float32(found)
        M = self.last.copy()
        M[:, 2] /= self.k
        return M

    def _fit(self, p, q, before):
        if len(p) < 4:
            return None
        M, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=1000, confidence=.995, refineIters=20)
        if M is not None and len(p) >= 8 and inl.sum() >= max(6, .4 * len(p)) and .4 < np.hypot(M[0, 0], M[1, 0]) < 2.5:
            return M
        d = np.median(q - before, 0)  # too few points for size and turn: keep those and slide
        if (np.linalg.norm(q - before - d, axis=1) < 1.5).mean() < .5:
            return None
        return self.last + np.float32([[0, 0, d[0]], [0, 0, d[1]]])


def carry(mask, M, size=None):
    h, w = mask.shape[:2]
    return cv2.warpAffine(mask, M, size or (w, h), flags=cv2.INTER_LINEAR)
