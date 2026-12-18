"""Export an ablation table and both versions' clip-level maxima."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from main import Search, visual_prompt
from regions import fuse


def compare(index, query_path, output):
    model = Search(index)
    queries = json.loads(query_path.read_text(encoding='utf8'))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'ablation.csv').open('w', newline='', encoding='utf8') as f, \
            (output / 'clip_maxima.csv').open('w', newline='', encoding='utf8') as g:
        ablation = csv.writer(f, lineterminator='\n')
        maxima = csv.writer(g, lineterminator='\n')
        ablation.writerow(['id', 'variant', 'video_id', 'time_s', 'score'])
        maxima.writerow(['id', 'variant', 'video_id', 'time_s', 'score'])
        for q in queries:
            text = q['text']
            vector = model.embed(visual_prompt(text))
            wide = model.matrix @ vector
            variants = {
                'frozen': wide,
                'same_prompt_crops': fuse(wide, model.local @ vector, model.parents),
                'focused_crops_and_scene': model.scores(text, spatial_only=True),
                'final': model.scores(text),
            }
            for label, scores in variants.items():
                best = int(scores.argmax())
                ablation.writerow([q['id'], label, *model.rows[best], f'{scores[best]:.6f}'])
                for ids, _, _ in model.clips:
                    i = ids[np.argmax(scores[ids])]
                    maxima.writerow([q['id'], label, *model.rows[i], f'{scores[i]:.6f}'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=Path('index'))
    parser.add_argument('--queries', type=Path, default=Path('queries.json'))
    parser.add_argument('--out', type=Path, default=Path('reports'))
    args = parser.parse_args()
    compare(args.index, args.queries, args.out)
