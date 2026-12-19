"""Index silent MP4s and retrieve a frame per query with quantized CLIP."""
import argparse
from functools import lru_cache
import json
import os
import re
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

from evidence import COLORS, vivid
from rejection import decide, BRIGHT, MIN_PIXELS
from temporal import split_order, ordered_search
from regions import fuse, motion_features, moving_box, thumbnail, tiles

ort.disable_telemetry_events()

MODEL = 'Xenova/clip-vit-base-patch32'
REV = '6b7c523703ae26e39be4b03774966f8571c7f523'
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def asset(name):
    if os.getenv('CLIP_DIR'):
        return str(Path(os.environ['CLIP_DIR']) / name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL, name, revision=REV)


def encoder(kind):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(asset(f'onnx/{kind}_model_quantized.onnx'),
                                opts, providers=['CPUExecutionProvider'])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def samples(path, fps):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.cctx.thread_count = 3
        start = stream.start_time
        tick = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            if start is None:
                start = frame.pts
            t = float((frame.pts - start) * stream.time_base)
            if t * fps + 1e-7 >= tick:
                tick = int(t * fps + 1e-7) + 1
                yield t, frame


class Batches:
    """Separate buffers keep the full-frame batch composition from checkpoint 1."""
    def __init__(self, model):
        self.model = model
        self.batch = []
        self.vectors = []

    def add(self, image):
        self.batch.append(np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC)))
        if len(self.batch) == 8:
            self.flush()

    def flush(self):
        if not self.batch:
            return
        pixels = np.stack(self.batch).astype(np.float32) / 255
        inputs = ((pixels - MEAN) / STD).transpose(0, 3, 1, 2).copy()
        self.vectors.append(unit(self.model.run(None, {'pixel_values': inputs})[0]))
        self.batch.clear()

    def save(self, path):
        self.flush()
        np.save(path, np.concatenate(self.vectors))


def index(args):
    begin = perf_counter()
    if not 0 < args.fps < float('inf'):
        raise ValueError('fps must be positive and finite')
    model = encoder('vision')
    frames, crops = Batches(model), Batches(model)
    rows, regions, motion = [], [], []
    colors = []
    for path in sorted(args.videos.iterdir()):
        if path.suffix.lower() != '.mp4':
            continue
        previous, next_grid, thumbs = None, 0, []
        for t, frame in samples(path, args.fps):
            row = len(rows)
            rows.append([path.stem, t])
            image = frame.to_image()
            colors.append(vivid(image))
            frames.add(image)
            current = thumbnail(image)
            box = moving_box(image.size, previous, current)
            thumbs.append(current)
            previous = current
            if box is not None:
                crops.add(image.crop(box))
                regions.append([row, 'change', box])
            if t >= next_grid:
                for box in tiles(image.size):
                    crops.add(image.crop(box))
                    regions.append([row, 'tile', box])
                next_grid = (int(t / 10) + 1) * 10
        if thumbs:
            features = motion_features(thumbs, image.size, args.fps)
            motion.extend(features.round(5).tolist())
            print(f'{path.stem}: {len(thumbs)} samples', flush=True)
    if not rows:
        raise ValueError('No timestamped MP4 frames found')
    args.out.mkdir(parents=True, exist_ok=True)
    frames.save(args.out / 'frames.npy')
    crops.save(args.out / 'regions.npy')
    meta = dict(model=MODEL, revision=REV, fps=args.fps, frames=rows, regions=regions, motion=motion, colors=colors)
    (args.out / 'metadata.json').write_text(json.dumps(meta), encoding='utf8')
    print(json.dumps(dict(device='CPU', frames=len(rows), regions=len(regions),
                          seconds=perf_counter()-begin,
                          bytes=sum((args.out / f).stat().st_size for f in
                                    ('frames.npy', 'metadata.json', 'regions.npy')))))


def visual_prompt(text):
    """Focus on visible subjects. This heuristic does not establish chronology."""
    phrase = re.sub(r'^(find|show)( me)?\s+', '', text.strip(), flags=re.I)
    subject = re.split(r'\s+(?:after|before)\s+', phrase, maxsplit=1, flags=re.I)[0]
    return 'a photo of ' + subject.strip().rstrip('.').lower()


# Remove trailing scene context from the crop prompt, retaining the full prompt globally.
CONTEXT = re.compile(r'\s+(?:with|near|at|between|next to|behind|on|across|through|'
                     r'resting|to the left of|to the right of)\s+')
PLACE = re.compile(r'\b(area|room|hall|hallway|station|lobby|gym|court|corridor|lot|street|park)$')
INTERACTION = re.compile(r'\b(?:bend(?:s|ing)?|lean(?:s|ing)?) (?:down )?over (.+)')
REACH = re.compile(r'\breach(?:es|ing)? (?:towards?|for|into|across) (.+)')
RISE = re.compile(r'\b(?:get(?:ting|s)? up|stand(?:s|ing)? up|ris(?:e|es|ing) from)\b')


class Search:
    def __init__(self, folder, cache_size=256):
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf8'))
        if (meta['model'], meta['revision']) != (MODEL, REV):
            raise ValueError('Incompatible index')
        self.rows = meta['frames']
        self.fps = meta['fps']
        if 'colors' not in meta:
            raise ValueError('Rebuild the index using checkpoint 3 before searching')
        self.colors = np.asarray(meta['colors'])
        self.matrix = np.load(folder / 'frames.npy', allow_pickle=False)
        self.local = np.load(folder / 'regions.npy', allow_pickle=False)
        self.parents = np.array([r[0] for r in meta['regions']])
        self.change = np.array([r[1] == 'change' for r in meta['regions']])
        self.clips = []
        # A single index pass groups rows by clip. Never compare motion across a cut.
        for name in dict.fromkeys(row[0] for row in self.rows):
            ids = np.array([i for i, row in enumerate(self.rows) if row[0] == name])
            grid = np.flatnonzero(~self.change & (self.parents >= ids[0]) &
                                  (self.parents <= ids[-1]))
            motion = np.asarray([meta['motion'][i] for i in ids], dtype=np.float32)
            self.clips.append((ids, grid.reshape(-1, motion.shape[1]-1), motion))
        self.tokenizer = Tokenizer.from_file(asset('tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=77)
        self.text = encoder('text')

        # Per-instance cache, scoped to this model. A zero limit is the benchmark control.
        self.embed = lru_cache(maxsize=cache_size)(self._encode_text)

    def _encode_text(self, prompt):
        ids = np.array([self.tokenizer.encode(prompt).ids], dtype=np.int64)
        return unit(self.text.run(None, {'input_ids': ids})[0])[0]

    def scores(self, text, baseline=False, spatial_only=False):
        prompt = visual_prompt(text)
        wide_vector = self.embed(prompt)
        wide = self.matrix @ wide_vector
        if baseline:
            return wide
        phrase = prompt.removeprefix('a photo of ')
        head = CONTEXT.split(phrase, maxsplit=1)[0]
        if PLACE.search(head):
            scene = self.embed('a security camera view of ' + head)
            return .75 * (self.matrix @ scene) + .25 * wide

        bend = INTERACTION.search(phrase)
        reach = REACH.search(phrase)
        rise = RISE.search(phrase)
        if spatial_only or not (bend or reach or rise):
            detail = wide_vector if head == phrase else self.embed('a photo of '+head)
            local_query = .75 * detail + .25 * wide_vector
            return fuse(wide, self.local @ local_query, self.parents)

        # Match the relation's object in a smaller view. Keep the complete query
        # as a clip-level prior so a close-up need not include the whole scene.
        target = (bend or reach).group(1) if bend or reach else phrase
        vector = wide_vector if target == phrase else self.embed('a photo of '+target)
        local = self.local @ vector
        moving = np.full_like(wide, -np.inf)
        moving[self.parents[self.change]] = local[self.change]
        scores = wide.copy()
        for ids, grid, motion in self.clips:
            prior = wide[ids].max()
            if reach:
                # Locate a recurring target, then prefer motion settling near it.
                tile_scores = local[grid].mean(axis=0)
                tile = int(tile_scores.argmax())
                pause = np.clip(motion[:, 1+tile] / 3, 0, 1)
                scores[ids] = .5*prior + .3*tile_scores[tile] + .2*wide[ids] + .04*pause
            else:
                active = moving[ids]
                if not np.isfinite(active).any():
                    continue
                active = np.where(np.isfinite(active), active, active[np.isfinite(active)].min())
                scores[ids] = .6*prior + .4*active
                if rise:
                    strength = motion[:, 0]
                    scores[ids] += .025 * strength / max(1., strength.max())
        return scores

    def evaluate(self, q):
        clauses = split_order(q['text'])
        if clauses:
            match = ordered_search(self, clauses)
            if match is None:
                return dict(id=q['id'], status='NOT_FOUND'), 'no supported sequence'
            i, score, peaks = match
            color = BRIGHT.search(clauses[0])
            if color and self.colors[i, COLORS.index(color[1])] < MIN_PIXELS:
                return dict(id=q['id'], status='NOT_FOUND'), 'insufficient colour support'
            video, t = self.rows[i]
            ref_times = ', '.join(str(self.rows[j][1]) for j in peaks)
            return (dict(id=q['id'], status='FOUND', video_id=video,
                         time_s=round(t, 6), score=round(score, 6)),
                    f'{clauses[1]} {ref_times} s in {video}')
        scores = self.scores(q['text'])
        phrase = visual_prompt(q['text']).removeprefix('a photo of ')
        i, score, reason = decide(self, phrase, scores)
        if reason:
            return dict(id=q['id'], status='NOT_FOUND'), reason
        video, t = self.rows[i]
        return dict(id=q['id'], status='FOUND', video_id=video,
                    time_s=round(t, 6), score=round(score, 6)), ''

    def answer(self, q):
        return self.evaluate(q)[0]


def search(args):
    queries = json.loads(args.queries.read_text(encoding='utf8'))
    engine = Search(args.index, cache_size=0 if args.no_cache else 256)
    answers = [engine.answer(q) for q in queries]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(answers, indent=2) + '\n', encoding='utf8')
    if args.benchmark and queries:
        times = []
        for _ in range(5):
            for q in queries:
                start = perf_counter()
                engine.answer(q)
                times.append((perf_counter()-start)*1000)
        print('Warm search ms p50, p95:', np.percentile(times, [50, 95]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    for func, paths in [(index, ['videos', 'out']), (search, ['index', 'queries', 'out'])]:
        sub = commands.add_parser(func.__name__)
        sub.set_defaults(run=func)
        for name in paths:
            sub.add_argument('--'+name, required=True, type=Path)
        if func is index:
            sub.add_argument('--fps', type=float, default=2)
        else:
            sub.add_argument('--no-cache', action='store_true')
            sub.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    args.run(args)
