"""Index silent MP4s and retrieve a frame per query with quantized CLIP."""
import argparse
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


def index(args):
    begin = perf_counter()
    model = encoder('vision')
    rows, vectors, batch = [], [], []

    def flush():
        pixels = np.stack(batch).astype(np.float32) / 255
        inputs = ((pixels - MEAN) / STD).transpose(0, 3, 1, 2).copy()
        vectors.append(unit(model.run(None, {'pixel_values': inputs})[0]))
        batch.clear()

    for path in sorted(args.videos.iterdir()):
        if path.suffix.lower() != '.mp4':
            continue
        for t, frame in samples(path, args.fps):
            rows.append([path.stem, t])
            batch.append(np.asarray(frame.to_image().resize((224, 224), Image.Resampling.BICUBIC)))
            if len(batch) == 8:
                flush()
    if batch:
        flush()
    if not rows:
        raise ValueError('No timestamped MP4 frames found')
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / 'frames.npy', np.concatenate(vectors))
    meta = dict(model=MODEL, revision=REV, fps=args.fps, frames=rows)
    (args.out / 'metadata.json').write_text(json.dumps(meta), encoding='utf8')
    print(json.dumps(dict(device='CPU', frames=len(rows), seconds=perf_counter()-begin,
                          bytes=sum((args.out / f).stat().st_size for f in
                                    ('frames.npy', 'metadata.json')))))


def visual_prompt(text):
    """Focus on visible subjects. This heuristic does not establish chronology."""
    phrase = re.sub(r'^(find|show)( me)?\s+', '', text.strip(), flags=re.I)
    subject = re.split(r'\s+(?:after|before)\s+', phrase, maxsplit=1, flags=re.I)[0]
    return 'a photo of ' + subject.strip().rstrip('.').lower()


class Search:
    def __init__(self, folder):
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf8'))
        if (meta['model'], meta['revision']) != (MODEL, REV):
            raise ValueError('Incompatible index')
        self.rows = meta['frames']
        self.matrix = np.load(folder / 'frames.npy', allow_pickle=False)
        self.tokenizer = Tokenizer.from_file(asset('tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=77)
        self.text = encoder('text')

    def scores(self, text, raw=False):
        if not raw:
            text = visual_prompt(text)
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        query = unit(self.text.run(None, {'input_ids': ids})[0])
        return self.matrix @ query[0]

    def answer(self, q):
        scores = self.scores(q['text'])
        i = int(scores.argmax())
        video, t = self.rows[i]
        return dict(id=q['id'], status='FOUND', video_id=video,
                    time_s=round(t, 6), score=round(float(scores[i]), 6))


def search(args):
    queries = json.loads(args.queries.read_text(encoding='utf8'))
    engine = Search(args.index)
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
            sub.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    args.run(args)
