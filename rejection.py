"""Validate explicit visual constraints independently of the retrieval score."""
import re
import numpy as np
from evidence import COLORS

BRIGHT = re.compile(r'\b(?:bright|vivid|neon)[ -]+(' + '|'.join(COLORS) + r')\b')
PLACE = re.compile(r'\b(?:in|inside|of|at) ((?:the |a |an )?(?:[\w-]+ ){0,2}'
                   r'(?:room|gym|hallway|corridor|lobby|court|garage|office|kitchen|'
                   r'playground|warehouse|classroom|station|cafeteria|parking lot))\b')
EXCHANGE = re.compile(r'\b(?:exchange|handoff|transaction) (?:across|over|at) (.+?) '
                      r'(?:as|while|when) (.+?) (?:reaches|passes|hands|gives|takes)\b')
MIN_PIXELS = 12
CONFLICT = .025


def transition(values, width=2):
    """Contrast evidence for the actor before and after a possible handoff."""
    out = np.zeros_like(values)
    if len(values) >= 2*width+1:
        means = np.convolve(values, np.ones(width)/width, mode='valid')
        out[width:-width] = means[width+1:] - means[:-width-1]
    return out


def object_prompt(phrase):
    words = re.split(r'\s+(?:riding|standing|walking|driving|running|parked|resting|'
                     r'beside|near|on|at|inside|in|with|between|across|wearing)\s+', phrase)[0]
    words = re.sub(r'\b(?:a|an|the|small|large|bright|'+'|'.join(COLORS)+r')\b', '', words)
    return 'a photo of a ' + ' '.join(words.split())


def decide(model, phrase, scores):
    """Return candidate row, ranking score and optional rejection reason."""
    i = int(scores.argmax())
    score = float(scores[i])
    handoff = EXCHANGE.search(phrase)
    if handoff:
        surface = model.local @ model.embed('a photo of '+handoff[1])
        actor = model.matrix @ model.embed('a photo of '+handoff[2])
        pooled = np.full_like(actor, -np.inf)
        np.maximum.at(pooled, model.parents, surface)
        clip = max(model.clips, key=lambda c: pooled[c[0]].max())[0]
        delta = transition(actor[clip])
        if delta.max() > 0:
            i = int(clip[delta.argmax()])
            score = float(pooled[clip].max()+delta.max())

    scene = PLACE.search(phrase)
    if scene:
        place = model.matrix @ model.embed('a photo of '+scene[1])
        clip = max(model.clips, key=lambda c: place[c[0]].max())[0]
        obj = model.local @ model.embed(object_prompt(phrase))
        here = (model.parents >= clip[0]) & (model.parents <= clip[-1])
        gap = float(obj.max() - obj[here].max())
        if gap > CONFLICT:
            return i, score, f'scene conflict (object gap {gap:.4f})'
        i = int(clip[scores[clip].argmax()])
        score = float(scores[i])

    color = BRIGHT.search(phrase)
    if color:
        channel = COLORS.index(color[1])
        pixels = int(model.colors[i, channel])
        if pixels < MIN_PIXELS:
            return i, score, f'bright {color[1]} support {pixels}/256'
    return i, score, ''
