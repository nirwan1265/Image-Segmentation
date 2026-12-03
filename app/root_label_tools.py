"""Native-pixel mask edits for root review; no models, files, or GUI state."""

from collections import deque
import math

import cv2
import numpy as np


def rectangle_bounds(start, end, shape):
    """Clipped half-open bounds: floor the near edge, ceil the far edge."""
    h, w = shape
    values = (*start, *end)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Rectangle coordinates must be finite.')
    if start[0] == end[0] or start[1] == end[1]:
        return None
    x0 = max(0, min(w, math.floor(min(start[0], end[0]))))
    y0 = max(0, min(h, math.floor(min(start[1], end[1]))))
    x1 = max(0, min(w, math.ceil(max(start[0], end[0]))))
    y1 = max(0, min(h, math.ceil(max(start[1], end[1]))))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def brush_patch(mask, start, end, radius, shape='Round', add=False):
    """Return the changed region only, for a continuous round/square stroke."""
    if mask.ndim != 2 or not 1 <= radius <= 1000 or int(radius) != radius:
        raise ValueError('Use a 2D mask and an integer brush radius of 1-1000 source pixels.')
    if shape not in ('Round', 'Square'):
        raise ValueError('Brush shape must be Round or Square.')
    if not all(math.isfinite(v) for v in (*start, *end)):
        raise ValueError('Brush coordinates must be finite.')
    radius = int(radius)
    a, b = tuple(round(v) for v in start), tuple(round(v) for v in end)
    box = rectangle_bounds((min(a[0], b[0])-radius-2, min(a[1], b[1])-radius-2),
                           (max(a[0], b[0])+radius+3, max(a[1], b[1])+radius+3), mask.shape)
    if box is None:
        return None, None
    x0, y0, x1, y1 = box
    patch = mask[y0:y1, x0:x1].astype(np.uint8)
    a, b = (a[0]-x0, a[1]-y0), (b[0]-x0, b[1]-y0)
    value = int(bool(add))
    if shape == 'Round':
        cv2.line(patch, a, b, value, 2*radius)
        cv2.circle(patch, a, radius, value, -1)
        cv2.circle(patch, b, radius, value, -1)
    else:
        # The convex hull of endpoint squares is their continuous swept area.
        vertices = np.array([(p[0]+dx, p[1]+dy) for p in (a, b)
                             for dx, dy in ((-radius,-radius),(-radius,radius),
                                            (radius,radius),(radius,-radius))], dtype=np.int32)
        cv2.fillConvexPoly(patch, cv2.convexHull(vertices), value)
    return box, patch.astype(bool)


def small_components(mask, min_area):
    """Propose removing 8-connected foreground regions strictly BELOW min_area.

    No largest-component rule, pruning, hole filling, or width thresholding.
    Attached fine tips stay with their component; disconnected roots can be lost.
    """
    if mask.ndim != 2 or int(min_area) != min_area or min_area < 0:
        raise ValueError('Use a 2D mask and a nonnegative integer component area.')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8)
    remove = stats[:, cv2.CC_STAT_AREA] < min_area
    remove[0] = False
    removed = remove[labels]
    return dict(removed=removed, components=count-1,
                removed_components=int(remove.sum()), removed_pixels=int(removed.sum()),
                min_area=int(min_area))


class MaskEditHistory:
    """Bit-packed patch Undo, bounded to 64 MiB and 30 completed operations."""

    def __init__(self, max_bytes=64*1024*1024, max_steps=30):
        self.max_bytes, self.max_steps = max_bytes, max_steps
        self.edits = deque(); self.active = None; self.bytes = 0

    def begin(self):
        self.end()
        self.active = []

    def capture(self, mask, box):
        if self.active is None:
            raise RuntimeError('Begin an edit before capturing its pixels.')
        x0, y0, x1, y1 = box
        before = np.packbits(mask[y0:y1, x0:x1].reshape(-1))
        self.active.append((box, before))

    def end(self):
        if self.active:
            size = sum(bits.nbytes for _, bits in self.active)
            self.edits.append((self.active, size)); self.bytes += size
            while self.edits and (self.bytes > self.max_bytes or len(self.edits) > self.max_steps):
                _, discarded = self.edits.popleft(); self.bytes -= discarded
        self.active = None

    def undo(self, mask):
        self.end()
        if not self.edits:
            return False
        patches, size = self.edits.pop(); self.bytes -= size
        # Stroke patches can overlap; replay backwards to restore the start.
        for (x0, y0, x1, y1), before in reversed(patches):
            restored = np.unpackbits(before, count=(x1-x0)*(y1-y0)).reshape(y1-y0, x1-x0)
            mask[y0:y1, x0:x1] = restored > 0
        return True
