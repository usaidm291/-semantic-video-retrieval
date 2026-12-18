"""Small auxiliary features from the very same sampled frames."""
import numpy as np
from PIL import Image

COLORS = ('red','orange','yellow','green','blue','purple','pink')


def vivid(image):
    """Peak local fraction of bright saturated pixels in 16x16 windows."""
    rgb = np.asarray(image.resize((160,96),Image.Resampling.BILINEAR).convert('HSV'))
    hue, sat, value = rgb.transpose(2,0,1)
    edges = [0, 12, 30, 51, 115, 172, 213, 244, 256]
    bins = (np.searchsorted(edges, hue, side='right')-1) % len(COLORS)
    valid = (sat >= 125) & (value >= 145)
    out = []
    for i in range(len(COLORS)):
        m = np.pad(valid & (bins == i), ((1,0),(1,0))).cumsum(0).cumsum(1)
        sums = m[16:,16:]-m[:-16,16:]-m[16:,:-16]+m[:-16,:-16]
        out.append(int(sums.max()))
    return out
