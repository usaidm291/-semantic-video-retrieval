"""Parse temporal clauses and select target peaks within a single clip."""
import re

import numpy as np


def split_order(text):
    """Return (requested event, relation, reference) for either clause order."""
    clean = re.sub(r'^(?:show|find)(?: me)?\s+', '', text.strip().lower()).rstrip('.')
    prefix = re.fullmatch(r'(after|before)\s+(.+?),\s*(.+)', clean)
    if prefix:
        rel, reference, target = prefix.groups()
        target = re.sub(r'^(?:show|find)(?: me)?\s+', '', target)
    else:
        suffix = re.fullmatch(r'(.+?),?\s+(after|before)\s+(.+)', clean)
        if not suffix:
            return None
        target, rel, reference = suffix.groups()
    return target.strip(), rel, reference.strip()


def anchors(target, reference):
    """Convert reference clauses into independent visual descriptions."""
    gone = re.fullmatch(r'(.+?)\s+(?:are|is|have|has)\s+(?:gone|left|disappeared)', reference)
    if gone:
        return [item.strip() for item in gone[1].split(' and ')]
    arrival = re.fullmatch(r'(.+?)\s+(?:(?:has|have) )?(?:arrived|arrives) there', reference)
    destination = re.search(r'\b(?:towards?|to|at|near) (.+)$', target)
    if arrival and destination:
        # Reuse the motion-settling cue at the named destination.
        return [arrival[1] + ' reaching toward ' + destination[1]]
    if re.match(r'^(bending|walking|running|sitting|standing|leaning)\b', reference):
        reference = 'a person ' + reference
    return [re.sub(r'\s+(?:appears|appeared|comes into view)$', '', reference)]


def pair_events(clips, target, references, relation):
    """Constrain selection to the same clip. Peaks are proxies for event times."""
    best = None
    for ids, _, _ in clips:
        if len(ids) < 2:
            continue
        peaks = [int(ids[s[ids].argmax()]) for s in references]
        ordered = ids[ids > max(peaks)] if relation == 'after' else ids[ids < min(peaks)]
        if not len(ordered):
            continue
        i = int(ordered[target[ordered].argmax()])
        # Avoid pairing a high peak in one clip with weak tails in another,
        # or inventing a reversed event from noise on the wrong side.
        if target[i] < target.max() - .025:
            continue
        if any(s[p] < s.max() - .035 for s, p in zip(references, peaks)):
            continue
        score = .75*float(target[i]) + .25*float(np.mean([s[p] for s,p in zip(references, peaks)]))
        if best is None or score > best[1]:
            best = i, score, peaks
    return best


def settled_rise(scores, clips, fps):
    """Prefer the settled state one second after sustained upward motion."""
    result = scores.copy()
    lag = max(1, round(fps))
    for ids, _, motion in clips:
        if len(ids) <= lag + 1:
            continue
        up = motion[:, 0]
        # Two successive intervals suppress isolated changes. Keep all offsets
        # within this video, even when a different clip immediately follows it.
        sustained = np.minimum(up[:-lag-1], up[1:-lag])
        result[ids[lag+1:]] += .04 * sustained / max(1., up.max())
    return result


def ordered_search(model, clauses):
    target, relation, reference = clauses
    phrases = anchors(target, reference)
    refs = [model.scores(p) for p in phrases]
    # Context matters for an occlusion or a postural state. For walking and
    # riding, retain the motion-centred crop signal from checkpoint 2.
    context = bool(re.search(r'\bin front of\b|\bupright\b|\bbehind\b', target))
    target_scores = model.scores(target, baseline=context)
    if relation == 'after' and re.search(r'\b(upright|back on (?:their|his|her) feet|standing again)\b', target):
        target_scores = settled_rise(target_scores, model.clips, model.fps)
    return pair_events(model.clips, target_scores, refs, relation)
