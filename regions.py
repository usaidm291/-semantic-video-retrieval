"""Overlapping context tiles and one inexpensive change proposal per sample."""
import math

import numpy as np
from PIL import Image


def tiles(size):
    """Cover every edge, including on vertical video. Target ~30% overlap."""
    width, height = size
    side = max(1, round(.42 * min(size)))

    def starts(length):
        steps = math.ceil((length - side) / (.7 * side))
        return np.linspace(0, length-side, steps+1).round().astype(int).tolist()

    for y in starts(height):
        for x in starts(width):
            yield (x, y, x+side, y+side)


def thumbnail(image):
    return np.asarray(image.resize((160, 90), Image.Resampling.BILINEAR).convert('L'),
                      dtype=np.int16)


def moving_box(size, previous, current):
    """Center a square context view on the strongest small region of change."""
    if previous is None:
        return None
    diff = np.maximum(np.abs(current - previous) - 12, 0)
    if diff.max() < 10:
        return None
    h, w = diff.shape
    # Use a summed-area table to compare all 12 x 12 blocks at once.
    a = np.pad(diff, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    k = 12
    energy = a[k:, k:] - a[k:, :-k] - a[:-k, k:] + a[:-k, :-k]
    y, x = np.unravel_index(energy.argmax(), energy.shape)
    side = max(1, round(.46 * min(size)))
    left = max(0, min(size[0]-side, round((x+k/2)*size[0]/w-side/2)))
    top = max(0, min(size[1]-side, round((y+k/2)*size[1]/h-side/2)))
    return left, top, left+side, top+side


def fuse(wide, local, parent, weight=.6):
    """Apply the best region to its own frame. Missing views retain the global score."""
    best = np.full_like(wide, -np.inf)
    np.maximum.at(best, parent, local)
    best = np.where(np.isfinite(best), best, wide)
    return (1 - weight) * wide + weight * best


def upward(a, b):
    """How much better do upward shifts explain the image change than downward ones?"""
    diff = np.abs(b - a)

    def gain(d):
        n = abs(d)
        shifted_error = np.abs(b[n:-n] - a[n+d:len(a)-n+d])
        return np.maximum(diff[n:-n] - shifted_error - 12, 0).sum()

    return max(0, max(gain(d) - gain(-d) for d in range(2, 12)))


def motion_features(thumbs, size, fps):
    """Store one rise value and one approach-to-pause value per tile and frame."""
    frames = np.stack(thumbs)
    count, height, width = frames.shape
    grid = list(tiles(size))
    result = np.zeros((count, 1+len(grid)), dtype=np.float32)
    for i in range(1, count):
        result[i, 0] = upward(frames[i-1], frames[i])
    window = max(1, round(2 * fps))
    if count < 2*window+1:
        return result
    delta = np.maximum(np.abs(np.diff(frames, axis=0)) - 12, 0)
    occupied = np.abs(frames - np.median(frames, axis=0)) > 35
    # Include space above the target, where an approaching hand or torso can appear.
    for j, (x, y, r, b) in enumerate(grid, 1):
        left, right = x * width // size[0], r * width // size[0]
        top, bottom = y * height // size[1], b * height // size[1]
        box = np.s_[:, max(0, top - (bottom-top)//2):bottom, left:right]
        speed = delta[box].sum((1, 2))
        support = np.minimum(1, occupied[box].sum((1, 2)) / 20)
        smooth = np.convolve(speed, np.ones(window)/window, mode='valid')
        change = np.log((smooth[:-window]+200)/(smooth[window:]+200))
        result[window:-window, j] = np.maximum(0, change)*support[window:-window]
    return result
